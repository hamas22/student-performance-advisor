# Student Performance Advisor — student-facing GUI update

## Install
Stop the old server (Ctrl+C). Copy app.py and gui.py into the Project root, replacing those files. Add student_chat.py, student_profiles.py, train_profile.py to the root; add tests/test_student_gui.py inside the existing tests directory. Do not replace train.py, model_utils.py, agent.py, predict.py, database.py, rag.py or graph.py from your working high-accuracy version. Keep your .env, models and data. Set FLASK_PORT=5001 in .env if port 5000 is occupied.

From the Project root:

```bash
./.venv/bin/python train_profile.py
./.venv/bin/python -m pytest -v
./.venv/bin/python gui.py
```

Open http://127.0.0.1:5001/gui (or the address printed in Terminal). Browser visits to / redirect to /gui; JSON API clients can still access the original / response. No additional Python libraries are required beyond the working project. The startup process checks the Chroma index and initializes Neo4j; failures are logged, and the chat can still use other available services.

## Student flow
General questions use /chat without a profile. Personal questions prompt for a form inside the conversation. Enter actual data from course start through the cutoff printed in the form. The new profile is saved in SQLite and the session stores only its reference. The user receives a random SPA identifier to load later. Keep it private. A historical OULAD numeric ID uses the existing model and enrollment record; choose a module and presentation if multiple records exist. Clear chat preserves the active profile; Switch student > Unload profile removes it from the session (not from SQLite).

## Model and limitations
The original high-feature model is not suitable for nine user-entered fields without inventing many unavailable details. train_profile.py trains two additional, real models from the current processed OULAD data. Six input features match course code, average score, submitted assessments, missed assessments, platform clicks and previous attempts. Attendance and weekly hours are optional and are used only for rule-based advice. The full name is optional and not used for prediction. Training is restricted to scored records with all six features. The cutoff and metadata fingerprint must match; retrain the profile models when the main model changes. The stored profile must also match the current model and cutoff. At day 224, an independent grouped holdout in the development environment produced 76.58% performance and 88.47% risk accuracy (4,232 test rows). These results do not guarantee individual outcomes or accuracy on new real students. Withdrawn recall was zero in the four-class profile test. OULAD module codes are anonymized, and the example Knowledge Graph courses cannot be reliably mapped to those codes. Profile analytics are self-reported summaries, not official assessment records. The RAG search uses a heuristic distance threshold and remains extractive. Both original and profile models use the score-availability proxy when the source data was prepared with it; actual grade release timing is not known. Day 224 is late in a course and not an early-warning horizon.

## Storage and privacy
The local SQLite file is data/student_advisor.db. The additional models are models/profile_models.pkl. Do not commit the SQLite file or .env to Git. The application binds to loopback and is a local demo, not an authenticated production student portal. Numeric OULAD IDs access historical data; saved SPA IDs act as private access tokens. A new Flask secret is generated on restart unless FLASK_SECRET_KEY is set in .env. Session state may therefore reset when restarting; the profile can still be loaded by ID. Production deployment needs identity verification, authorization, CSRF protection, secure session and retention/deletion controls.

## Tests
20 original and new route tests passed in a local test environment with service stubs for Chroma and Neo4j. Actual OULAD feature extraction, form-model training, SQLite persistence and actual prediction through /chat were also tested. Browser behavior and live Neo4j/Chroma integration on the target Mac still need a manual check.
