# Student Performance Advisor — how to run the GUI

## Install and run

From the project root, with Ollama already running and `qwen3.5:4b` pulled:

```powershell
.\.venv\Scripts\python.exe gui.py
```

Open http://127.0.0.1:5001/gui. Leave that terminal open. The first reply can take about a minute because the local model chooses the tools.

Startup checks the Chroma index and initializes the Neo4j course graph. If Neo4j is paused, the other tools can still answer. Set `FLASK_PORT` in `.env` if port 5001 is busy.

## What the chat does

The page talks to a LangGraph agent. The model can call three tools, then stop before five iterations:

- Regression: a predicted academic score from 0 to 100. The target is average assessment score, not Pass or Fail.
- ChromaDB: passages from the study guides.
- Neo4j: prerequisites, topics, related courses, and learning resources.

A what-if question, such as submitting more assignments, calls `compare_study_scenarios`. The reply includes both scores and states that the second score is an assumption, not a result that already happened.

## Model

`train_regression.py` saves `models/regression_model.pkl`. `python train.py` and `python train_profile.py` train that same regression model. The older classification files `trained_model.pkl` and `risk_model.pkl` are not what the agent calls. `python train.py --task classification` rebuilds them only if you need the old experiment.

The profile form stores the numbers the student types. The prediction uses submitted assignments, missed assignments, platform activity, and previous attempts. The typed average is not reused as the predicted score.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

`tests/test_real_tools.py` calls the saved regression model, the Chroma collection, Neo4j, and the scenario comparison. The Neo4j test is skipped only when the database cannot be reached. `tests/test_agent_loop.py` checks the five-iteration limit with a scripted model so the loop can be tested without waiting for Ollama.
