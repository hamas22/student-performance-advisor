
from flask import Flask, request, jsonify, redirect
from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path(__file__).resolve().parent / ".env")

from regression import predict_performance
from rag import ingest_documents
from graph import KnowledgeGraph


app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    if request.accept_mimetypes.best_match(["application/json", "text/html"]) == "text/html":
        return redirect("/gui")

    return jsonify({
        "name": "Student Performance Advisor",
        "status": "running",
        "version": "1.0",
        "endpoints": [
            "/health",
            "/chat",
            "/predict",
            "/rag/ingest",
            "/graph/init",
            "/auth/signup",
            "/auth/login",
            "/auth/logout",
            "/auth/me"
        ]
    })


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "application": "Student Performance Advisor"
    })


@app.route("/chat", methods=["POST"])
def chat():
    from student_chat import handle_chat
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify(error="Invalid request."), 400
    result, status = handle_chat(body)
    return jsonify(result), status


@app.route("/predict", methods=["POST"])
def predict():

    body = request.get_json(silent=True) or {}

    student_id = body.get("student_id")

    if student_id is None:
        return jsonify({
            "error": "student_id is required."
        }), 400

    try:

        result = predict_performance(
            student_id=student_id,
            module=body.get("module"),
            presentation=body.get("presentation"),
        )

        if isinstance(result, dict) and result.get("error"):
            return jsonify(result), 400

        return jsonify(result), 200

    except FileNotFoundError as error:

        return jsonify({
            "error": str(error)
        }), 503

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 404

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction service failed."
        }), 500


@app.route("/rag/ingest", methods=["POST"])
def rag_ingest():

    try:

        result = ingest_documents()

        return jsonify(result), 200

    except Exception as error:

        app.logger.exception("RAG ingestion failed")

        return jsonify({
            "error": str(error)
        }), 503


@app.route("/graph/init", methods=["POST"])
def graph_init():

    graph = KnowledgeGraph()

    try:

        result = graph.initialize()

        return jsonify(result), 200

    except RuntimeError as error:

        return jsonify({
            "error": str(error),
            "status": "neo4j_unavailable"
        }), 503

    finally:
        graph.close()


from student_chat import register_profile_routes
from gui import register_gui, initialize_services
from auth import register_auth

register_profile_routes(app)
register_auth(app)
register_gui(app)


if __name__ == "__main__":

    from dotenv import load_dotenv
    import os

    load_dotenv()

    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5001"))

    initialize_services(app)
    app.run(
        host=host,
        port=port,
        debug=False
    )
