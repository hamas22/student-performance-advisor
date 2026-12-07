# Student Performance Advisor

A local academic advising chatbot integrating machine learning, document retrieval, a course knowledge graph, and student analytics. The interface starts with a conversation and requests an academic profile only when a personal question requires it.

## Features

- **Academic performance prediction:** regression score from 0 to 100.
- **LangGraph agent:** local Ollama model chooses the regression tool, ChromaDB, or Neo4j, with at most five iterations.
- **Study-material search:** ChromaDB embeddings and extractive retrieval.
- **Knowledge graph:** Neo4j courses, topics, prerequisites, and learning resources.
- **Student profiles:** conditional form, session context, and local SQLite persistence.
- **Web interface:** Flask, HTML, CSS and JavaScript; no separate frontend build required.

## Getting Started — Run the Project

Follow these steps in order on your own computer. All commands must be executed from the project root (the folder containing `gui.py` and `requirements.txt`). You do not need to train the models again if the saved artifacts are included in the repository.

### Step 1 — Install the prerequisites

- Python **3.12** ([download](https://www.python.org/downloads/)).
- Git and [Git LFS](https://git-lfs.com/) for the large OULAD CSV files.
- A free Neo4j AuraDB instance (for the course knowledge graph).
- [Ollama](https://ollama.com/) with the local model used by the agent: `ollama pull qwen3.5:4b`.
- Internet access for Neo4j and the initial ChromaDB embedding model download.

### Step 2 — Clone or open the project

If you already cloned the repository, open that folder in VS Code and skip the clone command. Open a terminal using **Terminal → New Terminal**.

On macOS, install Git LFS with Homebrew if it is not installed:

```bash
brew install git-lfs
```

On Windows, install Git LFS from its [official website](https://git-lfs.com/).

Run the following commands on either platform. Replace `YOUR_REPOSITORY_URL` with the HTTPS URL from the repository's **Code** button.

```bash
git lfs install
git clone YOUR_REPOSITORY_URL
cd student-performance-advisor
git lfs pull
```

If you already cloned the project, run `git lfs install` and `git lfs pull` inside its root. If the repository is private, accept the collaborator invitation before cloning.

### Step 3 — Create the Python environment and install dependencies

Create your own virtual environment. Do not copy a `.venv` folder from another computer.

**macOS / Linux**

```bash
python3.12 --version
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python -c "import joblib, pandas, sklearn, catboost, flask, chromadb, neo4j; print('All libraries are ready')"
```

**Windows (PowerShell)**

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import joblib, pandas, sklearn, catboost, flask, chromadb, neo4j; print('All libraries are ready')"
```

Expected final message: `All libraries are ready`. The explicit interpreter paths avoid installing packages into the wrong Python environment; activation is not required. In VS Code, select this interpreter using **Python: Select Interpreter**.

### Step 4 — Configure Neo4j AuraDB

1. Open [Neo4j Aura Console](https://console.neo4j.io/) in your browser. Neo4j Desktop is not required.
2. Sign in and create a free AuraDB instance, or use an authorized team instance.
3. Download the generated connection credentials and wait until the instance is running.
4. Create your local `.env` file from `.env.example`. If you already have a working `.env`, do not overwrite it.

**macOS / Linux**

```bash
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
Copy-Item .env.example .env
```

Open `.env` in VS Code and replace the placeholders with the credentials from your Aura instance:

```dotenv
NEO4J_URI=neo4j+s://YOUR_INSTANCE.databases.neo4j.io
NEO4J_USER=YOUR_USERNAME
NEO4J_PASSWORD=YOUR_PASSWORD
FLASK_HOST=127.0.0.1
FLASK_PORT=5001
```

Use the actual username provided by Aura. The application reads `NEO4J_USER`, not `NEO4J_USERNAME`. Never commit the real `.env` file or share passwords in the repository. You may optionally set `FLASK_SECRET_KEY` to a private random value to preserve signed session references across restarts.

### Step 5 — Check the dataset and pretrained models

The team repository is intended to include these files:

```text
data/raw/
  studentInfo.csv
  studentAssessment.csv
  assessments.csv
  studentVle.csv
  vle.csv
  studentRegistration.csv
  courses.csv
data/documents/
  python_basics.txt
  python_functions.txt
  machine_learning.txt
  statistics.txt
data/processed_features.csv
models/
  trained_model.pkl
  risk_model.pkl
  model_info.json
  profile_models.pkl
  regression_model.pkl
  regression_info.json
```

**macOS / Linux**

```bash
ls -lh models/ data/processed_features.csv
ls -lh data/raw/
```

**Windows (PowerShell)**

```powershell
Get-ChildItem models, data/processed_features.csv
Get-ChildItem data/raw
```

If all four model files and the processed CSV exist and are compatible, **skip Step 6 and go directly to Step 7**. Keep the model files and processed CSV from the same training run. If raw data files are missing or contain Git LFS pointers, run `git lfs pull`. If they were not uploaded, download the original [OULAD dataset](https://analyse.kmi.open.ac.uk/open_dataset) and extract the seven CSV files directly into `data/raw/` before retraining.

### Step 6 — Train the models (only if needed)

Do this only when the saved main models or processed data are missing, incompatible, or intentionally being rebuilt. Training overwrites the generated artifacts. The following configuration reproduces the intended late-course experiment (day 224).

**macOS / Linux**

```bash
./.venv/bin/python train.py --cutoff 224 --use-score-proxy --selection-metric accuracy
./.venv/bin/python train_profile.py
./.venv/bin/python train_regression.py
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe train.py --cutoff 224 --use-score-proxy --selection-metric accuracy
.\.venv\Scripts\python.exe train_profile.py
.\.venv\Scripts\python.exe train_regression.py
```

Wait for the first command to finish successfully before running the second. If only `profile_models.pkl` is missing or incompatible, run **only** `train_profile.py` using the corresponding interpreter. It uses the processed data and model metadata without replacing the main models.

### Step 7 — Initialize and verify the services

These commands explicitly prepare and test RAG and Neo4j. The updated GUI also checks/initializes these services at startup. The first RAG run may download the local embedding model.

**macOS / Linux**

```bash
./.venv/bin/python rag.py ingest
./.venv/bin/python rag.py search "Python functions"
./.venv/bin/python neo4j_setup.py
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe rag.py ingest
.\.venv\Scripts\python.exe rag.py search "Python functions"
.\.venv\Scripts\python.exe neo4j_setup.py
```

`neo4j_setup.py` is the dedicated Neo4j setup script: it creates the constraints, nodes and relationships, then runs a verification query. `graph.py` can still be used directly and offers the same initialization when run as `python graph.py`.

Expected results:

- RAG ingest reports success (four documents and seven chunks with the original study materials).
- RAG search returns an answer and sources.
- Neo4j reports `Knowledge graph initialized.` and displays prerequisites/related courses.

ChromaDB telemetry warnings alone do not indicate failure if ingest and search succeed.

### Step 8 — Run the automated tests

**macOS / Linux**

```bash
./.venv/bin/python -m pytest -v
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Tests may mock external services, so verify the actual chatbot in Step 10 as well.

### Step 9 — Run the chatbot GUI

**macOS / Linux**

```bash
./.venv/bin/python gui.py
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe gui.py
```

Open **[http://127.0.0.1:5001/gui](http://127.0.0.1:5001/gui)** in your browser (or use the URL printed in the terminal).

Keep the terminal open while using the application. Press **Ctrl+C** to stop it. You do not need to start `app.py` separately. If port 5001 is busy, stop the previous project server or change `FLASK_PORT` in `.env` to `5002` and open `http://127.0.0.1:5002/gui` after restarting.

### Step 10 — Test the chatbot

| Test question | Expected behavior |
| --- | --- |
| What is Machine Learning? | Study-material answer |
| Find study materials about Python. | RAG answer and source names |
| What are the prerequisites for Machine Learning? | Neo4j course prerequisites |
| Predict my academic performance. | Student form if no profile is loaded, then real model prediction |
| Am I at risk? | Risk estimate using the loaded profile |
| How can I improve my academic performance? | Personalized advice |
| What is my average score? | Student academic information |

For a demo, fill the student form with fictitious data:

| Field | Sample value |
| --- | --- |
| Full name (optional) | Test Student |
| Subject name (optional) | Data Science |
| Average assessment score | 85 |
| Attendance | 90 |
| Study hours per week | 15 |
| Submitted assignments | 8 |
| Missed assignments | 1 |
| Platform activity | 500 |
| Previous attempts | 0 |

Click **Save My Data and Predict**. Ask a follow-up without re-entering the profile. A generated student ID can be used with **Load Existing Student** on the same installation. Real student data should correspond to the model's displayed cutoff. Do not use real personal information for a shared demo.

## Everyday Run — After the first setup

From the project root, use only the following command whenever you want to open the application again:

**macOS / Linux**

```bash
./.venv/bin/python gui.py
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe gui.py
```

Open [http://127.0.0.1:5001/gui](http://127.0.0.1:5001/gui). No reinstall or retraining is required unless dependencies, model artifacts, or data change.

## Architecture

A standalone diagram is available at [`docs/architecture.svg`](docs/architecture.svg) (opens in any browser; the version below is the same workflow).

```mermaid
flowchart TD
    A[Student question] --> B[LLM node]
    B -->|tool call| C[Tool node]
    B -->|final answer or ask user| D[End]
    C -->|iteration under 5| B
    C -->|iteration 5 used| E[Final answer: found and unresolved]
    E --> D
    C --> F[Regression model]
    C --> G[ChromaDB study materials]
    C --> H[Neo4j courses, topics, prerequisites, resources]
```

The graph state stores the messages, the tool results, and `iteration_count`. Each visit to the LLM node counts as one iteration. The agent stops early when the collected tool results are enough, and it does not make five fixed tool calls. Tool results go back to the LLM as JSON. Every iteration is logged with its number, action, tool input, and tool output. The latest run is written to `logs/latest_agent_run.json`.

## Project structure

```text
student-performance-advisor/
├── app.py                  # Flask API
├── gui.py                  # Student-facing web interface and startup
├── agent.py                # LangGraph agent, tools, and iteration loop
├── student_chat.py         # Chat API and student context
├── student_profiles.py     # Profile validation, persistence and prediction
├── train.py                # Feature engineering and earlier classification models
├── train_regression.py     # Regression model for the agent tool
├── regression.py           # Score prediction function
├── train_profile.py        # Separate form-compatible model training
├── model_utils.py          # Model adapters and ensembles
├── predict.py              # Earlier classification prediction helper
├── database.py             # Historical student analytics
├── rag.py                  # Document retrieval using ChromaDB
├── graph.py                # Neo4j graph operations
├── neo4j_setup.py          # Neo4j setup script (constraints, nodes, relationships)
├── data/                   # Raw, processed and learning materials
├── models/                 # Saved models and evaluation metadata
├── tests/                  # API and student GUI/backend tests
├── requirements.txt
├── .env.example
├── .gitignore
├── .gitattributes
└── README.md
```

Generated local folders/files (`.venv`, `chroma_db`, `data/student_advisor.db`, `.env`) are not part of the repository.

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/gui` | Student web interface |
| GET | `/health` | API health response |
| POST | `/chat` | Chat questions and routing |
| POST | `/predict` | Existing-student prediction |
| POST | `/student/profile` | Validate and save a new profile |
| POST | `/rag/ingest` | Initialize/rebuild study-material index |
| POST | `/graph/init` | Initialize graph |

The student-facing GUI hides developer-only controls. Use the code and tests for precise payloads.

## Evaluation results and limitations

Previously reported grouped holdout results from development at cutoff day 224 (not a guarantee of the models in every clone):

| Model | Accuracy |
| --- | ---: |
| Existing-student performance (four classes) | 80.94% |
| Existing-student academic risk (two classes) | 90.67% |
| New-student performance (five-feature form model) | 76.02% |
| New-student academic risk (five-feature form model) | 87.85% |

Check the actual saved evaluation metadata and training logs for the run you distribute. The models address different tasks and cohorts. At day 224 the prediction is late in a course, not an early-warning benchmark; students already withdrawn are excluded. Withdrawal recall was zero in the reported main four-class test. Score availability uses submission dates as a proxy; actual grade release dates are not known. Model probabilities are not calibrated. Attendance, study hours and subject names are not trained prediction features in the new-student model. The graded prediction path is the regression model in `regression_model.pkl`. Older classification artifacts remain in `models/` from earlier experiments. The agent uses a local Ollama model over a small document corpus, so an unfamiliar course name may be rejected by the graph tool. Set `OLLAMA_MODEL` in `.env` if you pull a different local model. The example graph is not a mapping of anonymized OULAD modules. This is an academic prototype, not an authenticated production student portal or an automated academic decision system.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `ModuleNotFoundError` | Use the exact virtual environment interpreter with `-m pip install -r requirements.txt`. |
| `externally-managed-environment` | Install into a virtual environment, not Homebrew/system Python. |
| Port 5001 already in use | Stop the old project server with Ctrl+C or set `FLASK_PORT=5002` in `.env`, restart and open the matching URL. |
| Prediction service unavailable | Check the saved artifacts and processed CSV; verify the interpreter, and retrain `train_profile.py` using the Step 6 command only if its artifact is missing or stale. Read terminal logs. |
| Neo4j unavailable | Check Aura status, internet, URI, username and password. Run the Step 7 graph command for your operating system. |
| Chroma telemetry warnings | Check whether ingest/search actually succeeds. The old Chroma version may log PostHog API incompatibilities; this is not proof of a failed retrieval. |
| Missing or tiny raw CSV | Install Git LFS and run `git lfs pull`, or obtain original OULAD data. |
| API JSON instead of chatbot | Open `/gui` explicitly. |

## Collaboration, privacy and data attribution

- Work on a feature branch (`git switch -c feature/my-change`) and use pull requests. Run tests before pushing; avoid changing binary models unnecessarily.
- Use `git lfs pull` after cloning or pulling updated LFS data. LFS storage/download quotas apply to the repository owner.
- Never commit `.env`, credentials, local virtual environments, private SQLite profiles or logs containing student information. SQLite profiles are local to each machine and do not sync between team members. Do not expose the local demo on the public internet.
- Load only trusted model pickle files from your own team; joblib/pickle loading can execute code. Keep compatible dependency versions and retrain when needed.

### Dataset credit

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. Scientific Data, 4, 170171. https://doi.org/10.1038/sdata.2017.171

Dataset: https://doi.org/10.24432/C5KK69 — licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The raw files are redistributed as the original OULAD data; `processed_features.csv` is a project-derived transformation with cutoff filtering and engineered features. The data license applies to OULAD and its derived data, not automatically to the project code.
