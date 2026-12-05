"""LangGraph agent for the Student Performance Advisor.

The workflow is an LLM node, a tool node, and conditional edges.
State keeps the messages, tool results, and an iteration counter.
The agent may call the regression model, ChromaDB, and Neo4j, then stop
early. It never plans five fixed tool calls. Five iterations is the maximum.
"""
import json
import os
import re
from pathlib import Path
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from graph import KnowledgeGraph
from rag import search_documents
from regression import predict_performance

BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "logs" / "latest_agent_run.json"
MAX_ITERATIONS = 5
COURSES = [
    "Python",
    "Statistics",
    "Linear Algebra",
    "Machine Learning",
    "Deep Learning",
]
TOOL_NAMES = {
    "predict_academic_performance",
    "compare_study_scenarios",
    "search_study_materials",
    "query_course_graph",
}

SYSTEM_PROMPT = """You are the Student Performance Advisor. You choose the next action from the user's request and the tool results already collected.

Tools:
- predict_academic_performance: regression model. It returns a predicted academic score from 0 to 100. Use it when the user asks for a mark, percentage, score, or academic performance. Pass only numbers that appear in the user message or the known student context. Use -1 for any number you do not know, and an empty string for an unknown student_id. If the student_id and the activity numbers are all unknown, ask the user for them and do not call this tool.
- compare_study_scenarios: regression comparison of the current numbers with one hypothetical change, such as submitting more work or missing fewer assignments. Use it only when the user asks what would happen if something changed. Both scores are model estimates. Say clearly that the alternative is an assumption, not a result that already happened.
- search_study_materials: ChromaDB search over study guides and learning strategies. Use it for explanations, study advice, and learning materials.
- query_course_graph: Neo4j graph of courses, topics, prerequisites, and learning resources. The course must be Python, Statistics, Linear Algebra, Machine Learning, or Deep Learning. info must be prerequisites, topics, resources, or related.

Rules:
- One question can require several tools. After every tool result, decide whether another tool, a question to the user, or the final answer is needed.
- Stop as soon as the collected results answer the question. Do not make extra tool calls.
- Scores, course lists, topics, resources, and document sources must come from tool JSON. If a tool returns an error, say that part is unavailable and do not call that tool again with the same input.
- Do not invent numbers, course names, or sources.
- If required student numbers or a course name are missing, ask a short question.
- Keep the final answer concise.
"""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration_count: int
    logs: list


def _optional_number(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "invalid"
    if number == -1:
        return None
    if number < 0 or number > 10000000:
        return "invalid"
    return number


def predict_academic_performance(
    student_id: str = "",
    module: str = "",
    presentation: str = "",
    submitted_assignments: float = -1,
    missed_assignments: float = -1,
    platform_activity: float = -1,
    previous_attempts: float = -1,
) -> str:
    """Predict a numeric academic performance score from 0 to 100 with the regression model.

    Use a real student_id when one is known. Otherwise pass submitted_assignments,
    missed_assignments, platform_activity, and previous_attempts. Pass -1 for any
    number that was not provided, and an empty string for an unknown id.
    """
    student_id = "" if student_id is None else str(student_id).strip()
    module = "" if module is None else str(module).strip()
    presentation = "" if presentation is None else str(presentation).strip()
    numbers = {}
    for name, value in {
        "submitted_assignments": submitted_assignments,
        "missed_assignments": missed_assignments,
        "platform_activity": platform_activity,
        "previous_attempts": previous_attempts,
    }.items():
        parsed = _optional_number(value)
        if parsed == "invalid":
            return json.dumps({"error": f"{name} must be a non-negative number or -1 if unknown."})
        numbers[name] = parsed
    try:
        result = predict_performance(
            student_id=student_id or None,
            module=module or None,
            presentation=presentation or None,
            **numbers,
        )
    except FileNotFoundError:
        return json.dumps({"error": "The regression model is unavailable."})
    except ValueError as error:
        return json.dumps({"error": str(error)})
    except Exception:
        return json.dumps({"error": "The regression tool failed."})
    return json.dumps(result)


def compare_study_scenarios(
    submitted_assignments: float = -1,
    missed_assignments: float = -1,
    platform_activity: float = -1,
    previous_attempts: float = -1,
    alternative_submitted_assignments: float = -1,
    alternative_missed_assignments: float = -1,
    alternative_platform_activity: float = -1,
    alternative_previous_attempts: float = -1,
) -> str:
    """Compare the current regression score with one hypothetical study scenario.

    The alternative numbers are assumptions. They are not something that has
    already happened, and neither score is a guaranteed result.
    """
    current_values = {
        "submitted_assignments": submitted_assignments,
        "missed_assignments": missed_assignments,
        "platform_activity": platform_activity,
        "previous_attempts": previous_attempts,
    }
    alternative_values = {
        "submitted_assignments": alternative_submitted_assignments,
        "missed_assignments": alternative_missed_assignments,
        "platform_activity": alternative_platform_activity,
        "previous_attempts": alternative_previous_attempts,
    }
    parsed = {}
    for label, values in (("current", current_values), ("hypothetical", alternative_values)):
        parsed[label] = {}
        for name, value in values.items():
            number = _optional_number(value)
            if number == "invalid" or number is None:
                return json.dumps({
                    "error": f"Provide every {label} activity number. Unknown values cannot be compared.",
                })
            parsed[label][name] = number
    try:
        current = predict_performance(**parsed["current"])
        hypothetical = predict_performance(**parsed["hypothetical"])
    except FileNotFoundError:
        return json.dumps({"error": "The regression model is unavailable."})
    except Exception:
        return json.dumps({"error": "The scenario comparison failed."})
    if current.get("error") or hypothetical.get("error"):
        return json.dumps({"error": current.get("error") or hypothetical.get("error")})
    difference = round(hypothetical["predicted_score"] - current["predicted_score"], 2)
    return json.dumps({
        "current_score": current["predicted_score"],
        "hypothetical_score": hypothetical["predicted_score"],
        "difference": difference,
        "scale": "0-100",
        "hypothetical": True,
        "current_inputs": parsed["current"],
        "hypothetical_inputs": parsed["hypothetical"],
        "note": (
            "The hypothetical score assumes the alternative inputs. "
            "It is a model estimate, not a result that has already happened "
            "and not a guaranteed outcome."
        ),
    })


def search_study_materials(query: str) -> str:
    """Retrieve study-guide passages from ChromaDB for a learning topic or question."""
    query = (query or "").strip()
    if not query:
        return json.dumps({"error": "A search query is required."})
    try:
        result = search_documents(query)
    except Exception:
        return json.dumps({"error": "Study-material search is unavailable."})
    passages = []
    for chunk in (result.get("retrieved_chunks") or [])[:3]:
        passages.append({
            "source": chunk.get("source"),
            "content": chunk.get("content"),
        })
    return json.dumps({
        "query": query,
        "sources": result.get("sources") or [],
        "passages": passages,
        "answer": result.get("answer"),
    })


def query_course_graph(course: str, info: str) -> str:
    """Query Neo4j for a course's prerequisites, topics, learning resources, or related courses.

    info must be one of: prerequisites, topics, resources, related.
    """
    match = next(
        (name for name in COURSES if name.lower() == (course or "").strip().lower()),
        None,
    )
    if not match:
        return json.dumps({
            "error": "Unknown course. Choose one of the stored courses.",
            "courses": COURSES,
        })
    graph = KnowledgeGraph()
    try:
        graph.connect()
        payload = graph.query_course(match, info)
    except Exception:
        return json.dumps({"error": "The course graph is unavailable.", "course": match})
    finally:
        graph.close()
    return json.dumps(payload)


TOOL_FUNCTIONS = {
    "predict_academic_performance": predict_academic_performance,
    "compare_study_scenarios": compare_study_scenarios,
    "search_study_materials": search_study_materials,
    "query_course_graph": query_course_graph,
}


def message_text(message):
    content = getattr(message, "content", "")
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        content = "\n".join(parts)
    text = str(content or "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def coerce_tool_calls(message):
    """Accept native tool calls, or a JSON tool request written in the message text."""
    if getattr(message, "tool_calls", None):
        return message
    text = message_text(message)
    decoder = json.JSONDecoder()
    tool_calls = []
    for match in re.finditer(r"[\{\[]", text):
        try:
            data, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        calls = data if isinstance(data, list) else [data]
        parsed = []
        for index, call in enumerate(calls):
            if not isinstance(call, dict):
                parsed = []
                break
            name = call.get("name") or call.get("tool")
            if name not in TOOL_NAMES:
                parsed = []
                break
            args = call.get("arguments") or call.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            parsed.append({
                "name": name,
                "args": args,
                "id": f"call_{index}",
                "type": "tool_call",
            })
        if parsed:
            tool_calls = parsed
            break
    if not tool_calls:
        return message
    return AIMessage(content="", tool_calls=tool_calls)


def _parse_output(raw):
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"text": raw}
    return raw


def build_agent(llm):
    """Compile the LangGraph workflow around the supplied chat model."""
    from langchain_core.tools import StructuredTool

    tools = [
        StructuredTool.from_function(function)
        for function in TOOL_FUNCTIONS.values()
    ]
    tool_llm = llm.bind_tools(tools)

    def agent_node(state: AgentState):
        iteration = int(state.get("iteration_count") or 0) + 1
        response = coerce_tool_calls(
            tool_llm.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        )
        action = "final_answer"
        tool_input = None
        if getattr(response, "tool_calls", None):
            action = "tool_call"
            tool_input = [
                {"tool": call["name"], "input": call.get("args") or {}}
                for call in response.tool_calls
            ]
        elif _asks_for_student_data(message_text(response)):
            action = "ask_user"
        logs = list(state.get("logs") or [])
        logs.append({
            "iteration": iteration,
            "reasoning": message_text(response)[:500] or None,
            "action": action,
            "tool_input": tool_input,
            "tool_output": None,
        })
        return {
            "messages": [response],
            "iteration_count": iteration,
            "logs": logs,
        }

    def tool_node(state: AgentState):
        last = state["messages"][-1]
        logs = list(state.get("logs") or [])
        outputs = []
        messages = []
        for call in last.tool_calls:
            name = call["name"]
            args = call.get("args") or {}
            function = globals().get(name)
            if function is None:
                raw = json.dumps({"error": f"Unknown tool: {name}"})
            else:
                try:
                    raw = function(**args)
                except TypeError:
                    raw = json.dumps({"error": f"Invalid input for {name}."})
                except Exception:
                    raw = json.dumps({"error": f"The {name} tool failed."})
            if not isinstance(raw, str):
                raw = json.dumps(raw)
            outputs.append({
                "tool": name,
                "input": args,
                "output": _parse_output(raw),
            })
            messages.append(ToolMessage(content=raw, tool_call_id=call["id"]))
        if logs:
            logs[-1]["tool_output"] = outputs
        return {"messages": messages, "logs": logs}

    def finalize_node(state: AgentState):
        note = HumanMessage(content=(
            "The iteration limit of 5 has been reached. Do not call any tool. "
            "Using only the tool results already in the conversation, state what "
            "was found and what is still unresolved. Do not invent scores or sources."
        ))
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
            note,
        ])
        text = message_text(response) or (
            "I used all 5 iterations. Review the tool results above for what was "
            "found; anything not present there is still unresolved."
        )
        logs = list(state.get("logs") or [])
        logs.append({
            "iteration": int(state.get("iteration_count") or MAX_ITERATIONS),
            "reasoning": "Iteration limit reached.",
            "action": "final_answer",
            "tool_input": None,
            "tool_output": None,
        })
        return {"messages": [note, AIMessage(content=text)], "logs": logs}

    def route_after_agent(state: AgentState):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    def route_after_tools(state: AgentState):
        if int(state.get("iteration_count") or 0) >= MAX_ITERATIONS:
            return "finalize"
        return "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", END: END},
    )
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


def _asks_for_student_data(text):
    lowered = (text or "").lower()
    clues = (
        "submitted assignment",
        "missed assignment",
        "platform activity",
        "previous attempt",
        "student id",
        "student_id",
    )
    return "?" in (text or "") and any(clue in lowered for clue in clues)


def _final_answer(messages):
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            return message_text(message)
    return ""


def _facts_from_logs(logs):
    score = None
    sources = []
    for entry in logs:
        for item in entry.get("tool_output") or []:
            payload = item.get("output")
            if not isinstance(payload, dict):
                continue
            if payload.get("predicted_score") is not None:
                score = payload["predicted_score"]
            for source in payload.get("sources") or []:
                if source and source not in sources:
                    sources.append(source)
    return score, sources


def get_llm():
    """Local Ollama chat model. Thinking mode is disabled so replies stay short."""
    from langchain_ollama import ChatOllama

    settings = {
        "model": os.getenv("OLLAMA_MODEL", "qwen3.5:4b"),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        "temperature": 0,
        "num_predict": 700,
    }
    try:
        return ChatOllama(reasoning=False, **settings)
    except TypeError:
        return ChatOllama(**settings)


def run_agent(question, context=None, llm=None):
    """Run one user question through the LangGraph loop."""
    question = (question or "").strip()
    if not question:
        raise ValueError("A question is required.")
    content = question
    if context:
        content += (
            "\n\nKnown student context. Use these values only as tool inputs. "
            "They are not a prediction:\n"
            + json.dumps(context)
        )
    model = llm or get_llm()
    graph = build_agent(model)
    state = graph.invoke(
        {
            "messages": [HumanMessage(content=content)],
            "iteration_count": 0,
            "logs": [],
        },
        config={"recursion_limit": 20},
    )
    logs = state.get("logs") or []
    answer = _final_answer(state.get("messages") or [])
    score, sources = _facts_from_logs(logs)
    result = {
        "answer": answer,
        "logs": logs,
        "iteration_count": int(state.get("iteration_count") or 0),
        "predicted_score": score,
        "sources": sources,
        "asked_for_input": score is None and _asks_for_student_data(answer),
    }
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text(json.dumps({
            "question": question,
            "context": context,
            **result,
        }, indent=2), encoding="utf-8")
    except OSError:
        pass
    return result


def execute_question(question, student_id=None, module=None, presentation=None):
    """Command-line and older callers. Personal ids are passed as agent context."""
    context = None
    if student_id not in (None, ""):
        context = {
            "student_id": str(student_id),
            "module": module or "",
            "presentation": presentation or "",
        }
    return run_agent(question, context=context)


if __name__ == "__main__":
    try:
        question = input("Ask Student Advisor: ")
        result = run_agent(question)
        print(result["answer"])
        print(json.dumps(result["logs"], indent=2))
    except Exception as error:
        print("Advisor error:", str(error))
