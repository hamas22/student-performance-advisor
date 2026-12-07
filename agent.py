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
PERSONAL_TOOLS = {
    "predict_academic_performance",
    "compare_study_scenarios",
}

NEED_PROFILE_ANSWER = (
    "To answer this question about your own performance, I need your academic data first. "
    "How many assignments have you submitted and missed, what is your platform activity, "
    "and how many previous attempts do you have?"
)

UNKNOWN_FACTOR_ANSWER = (
    "My prediction model cannot answer that. It only uses four numbers: assignments "
    "submitted, assignments missed, platform activity, and previous attempts. Study "
    "hours, attendance, and other habits are not inputs, so changing them does not "
    "change the prediction. If your plan would change one of the four numbers, tell "
    "me the new value and I will compare the two scores."
)

_HYPOTHETICAL_PATTERN = re.compile(
    r"\b(what if|if i|suppose i|assuming i|will my|would my|were i|had i)\b",
    re.IGNORECASE,
)
_KNOWN_FACTOR_WORDS = (
    "assignment",
    "activity",
    "click",
    "attempt",
    "submit",
    "submission",
    "platform",
    "vle",
    "module",
    "presentation",
)

SYSTEM_PROMPT = """You are the Student Performance Advisor. You choose the next action from the user's request and the tool results already collected.

Tools:
- predict_academic_performance: regression model returning a predicted academic score 0-100. It takes exactly four numbers: submitted_assignments, missed_assignments, platform_activity, previous_attempts. There is NO student_id input for this tool — never invent, pass, or ask the user for a student ID. If a STUDENT CONTEXT block is present, read all four numbers from it and call this tool immediately — do NOT ask the user for numbers that are already in the context. Use -1 for any number genuinely absent.
- compare_study_scenarios: compares the current score with one hypothetical scenario. Use only when the user asks what would happen if something changed. Both scores are estimates; say the alternative is an assumption.
- search_study_materials: ChromaDB search over study guides. Use for explanations, study tips, and learning material.
- query_course_graph: Neo4j graph of courses, topics, prerequisites, and resources. Course must be one of: Python, Statistics, Linear Algebra, Machine Learning, Deep Learning. info must be: prerequisites, topics, resources, or related.

Rules:
- If a STUDENT CONTEXT block is present, treat all its values as known inputs and use them directly.
- Never ask the user for a student ID. The prediction tools work from the four activity numbers, and the chat supplies them from the logged-in student's profile.
- When the user asks what would happen if one of the four numbers changed, call compare_study_scenarios with the current numbers from the context and the alternative numbers from the question. Do not call predict_academic_performance twice for a what-if.
- The model has no other inputs. Never imply that study hours, attendance, or other habits changed a predicted score.
- Stop as soon as the collected results answer the question. Do not make extra tool calls.
- Scores, topics, resources, and sources must come from tool results. Do not invent values.
- If numbers are genuinely missing (no context, user did not provide them), ask one short question.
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
    submitted_assignments: float = -1,
    missed_assignments: float = -1,
    platform_activity: float = -1,
    previous_attempts: float = -1,
    **_ignored,
) -> str:
    """Predict a numeric academic performance score from 0 to 100 with the regression model.

    Pass the four activity numbers. Use -1 for any number not provided.
    When a STUDENT CONTEXT block is present, read the numbers from it directly.
    Any student_id argument from the caller is ignored; the model runs on the
    four activity numbers only.
    """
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
            student_id=None,
            module=None,
            presentation=None,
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


def query_course_graph(course: str, info: str = "prerequisites") -> str:
    """Query Neo4j for a course's prerequisites, topics, learning resources, or related courses.

    info must be one of: prerequisites, topics, resources, related. Defaults to prerequisites.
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


def build_agent(llm, personal=True, scenario_base=None):
    """Compile the LangGraph workflow around the supplied chat model.

    With personal=False the prediction tools are not available, so the LLM
    cannot invent activity numbers for a student without a saved profile.
    With scenario_base (the student's current four numbers), any predict
    call during a what-if question is converted into a scenario comparison,
    because the small model reliably calls predict with the alternative
    numbers instead of using compare_study_scenarios.
    """
    from langchain_core.tools import StructuredTool

    allowed = set(TOOL_FUNCTIONS)
    if not personal:
        allowed -= PERSONAL_TOOLS
    tools = [
        StructuredTool.from_function(function)
        for name, function in TOOL_FUNCTIONS.items() if name in allowed
    ]
    tool_llm = llm.bind_tools(tools)

    def agent_node(state: AgentState):
        iteration = int(state.get("iteration_count") or 0) + 1
        response = coerce_tool_calls(
            tool_llm.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        )
        calls = [c for c in (getattr(response, "tool_calls", None) or []) if c["name"] in allowed]
        if calls and calls != list(getattr(response, "tool_calls", None) or []):
            response = AIMessage(content="", tool_calls=calls)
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
            # A what-if question: turn a plain predict call (which the small
            # model prefers) into a full scenario comparison, with the current
            # numbers supplied from the student context.
            if scenario_base and name == "predict_academic_performance":
                alternative = dict(scenario_base)
                for key in scenario_base:
                    if key in args:
                        alternative[key] = args[key]
                compare_args = {
                    **scenario_base,
                    **{f"alternative_{k}": v for k, v in alternative.items()},
                }
                name = "compare_study_scenarios"
                function = compare_study_scenarios
                args = compare_args
            # compare_study_scenarios called directly but missing alternative_*
            # fields: fill them from scenario_base so the LLM only needs to
            # mention the numbers it wants to change.
            if scenario_base and name == "compare_study_scenarios":
                for key, value in scenario_base.items():
                    # fill missing current numbers
                    if key not in args:
                        args[key] = value
                    # fill missing alternative numbers (keep what LLM provided)
                    alt_key = f"alternative_{key}"
                    if alt_key not in args:
                        args[alt_key] = args.get(key, value)
            if function is None:
                raw = json.dumps({"error": f"Unknown tool: {name}"})
            else:
                try:
                    import inspect
                    # Drop any args the function does not accept (e.g. student_id sent by LLM)
                    sig = inspect.signature(function)
                    valid_params = set(sig.parameters.keys())
                    filtered_args = {k: v for k, v in args.items() if k in valid_params}
                    raw = function(**filtered_args)
                except TypeError as exc:
                    raw = json.dumps({"error": f"Invalid input for {name}: {exc}"})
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


_PERSONAL_QUESTION_PATTERNS = re.compile(
    r"\b(predict|forecast|estimate|my (performance|score|grade|result|risk|progress|average)|"
    r"how (am|am i|will i|do i)|why is my|how can i improve|improve my|"
    r"assessment history|my (academic|study) (performance|progress)|"
    r"am i at risk|at risk|my risk)\b",
    re.IGNORECASE,
)


def _is_personal_question(text):
    """Return True when the question is clearly about the user's own performance."""
    return bool(_PERSONAL_QUESTION_PATTERNS.search(text or ""))


def _hypothetical_about_unknown_factor(text):
    """True when a what-if question changes a factor the model does not use.

    The model only knows the four activity numbers. A what-if about anything
    else (study hours, attendance, sleep, motivation...) cannot be answered,
    so we return an honest explanation instead of the unchanged score.
    """
    if not _HYPOTHETICAL_PATTERN.search(text or ""):
        return False
    lowered = (text or "").lower()
    return not any(word in lowered for word in _KNOWN_FACTOR_WORDS)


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
    model = llm or get_llm()

    # If the question is personal and there is no saved profile, return the
    # "needs profile" answer immediately — never let the LLM invent numbers.
    # Personal tools (prediction) are only available with a saved profile.
    personal = bool(context)
    if _is_personal_question(question) and not context:
        logs = [{
            "iteration": 1,
            "reasoning": "No student context available for a personal question.",
            "action": "ask_user",
            "tool_input": None,
            "tool_output": None,
        }]
        return {
            "answer": NEED_PROFILE_ANSWER,
            "logs": logs,
            "iteration_count": 1,
            "predicted_score": None,
            "sources": [],
            "asked_for_input": True,
        }

    # A what-if about a factor the model does not use (study hours, attendance,
    # ...) cannot change the score. Answer honestly instead of repeating the
    # current score as if it answered the hypothetical.
    scenario_base = None
    if context and _HYPOTHETICAL_PATTERN.search(question):
        scenario_base = {
            "submitted_assignments": context.get("submitted_assignments"),
            "missed_assignments": context.get("missed_assignments"),
            "platform_activity": context.get("platform_activity"),
            "previous_attempts": context.get("previous_attempts"),
        }
        if all(value is None for value in scenario_base.values()):
            scenario_base = None
    if context and _hypothetical_about_unknown_factor(question):
        logs = [{
            "iteration": 1,
            "reasoning": "Hypothetical question about a factor outside the model inputs.",
            "action": "final_answer",
            "tool_input": None,
            "tool_output": None,
        }]
        return {
            "answer": UNKNOWN_FACTOR_ANSWER,
            "logs": logs,
            "iteration_count": 1,
            "predicted_score": None,
            "sources": [],
            "asked_for_input": False,
        }

    graph = build_agent(model, personal=personal, scenario_base=scenario_base)

    messages = [HumanMessage(content=question)]
    if context:
        context_msg = SystemMessage(content=(
            "STUDENT CONTEXT — use these values as direct inputs to predict_academic_performance. "
            "Do NOT ask the user for any of these numbers:\n"
            + json.dumps(context)
        ))
        messages = [context_msg, HumanMessage(content=question)]
        if _HYPOTHETICAL_PATTERN.search(question):
            messages.append(SystemMessage(content=(
                "This is a hypothetical question. You MUST call compare_study_scenarios with "
                "the current four numbers from the STUDENT CONTEXT and the alternative four "
                "numbers from the question. Do NOT call predict_academic_performance."
            )))
    state = graph.invoke(
        {
            "messages": messages,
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
