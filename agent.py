
import re
import pandas as pd

from predict import predict_student
from rag import search_documents
from graph import KnowledgeGraph
from database import (
    get_student_history,
    get_student_average,
    get_student_activity
)


COURSES = [
    "Machine Learning",
    "Deep Learning",
    "Python",
    "Statistics",
    "Linear Algebra"
]


def classify_question(question):

    text = question.lower().strip()

    if not text:
        return {
            "route": "unknown",
            "reason": "Empty question.",
            "confidence": 0.0
        }

    # ML
    ml_words = [
        "predict", "prediction", "performance",
        "risk", "pass", "fail", "grade", "grades",
        "improve", "low", "academic"
    ]

    # RAG
    rag_words = [
        "explain", "study material", "materials",
        "resource", "tutorial", "what is",
        "how to learn", "teach me"
    ]

    # Neo4j
    graph_words = [
        "prerequisite", "prerequisites",
        "related course", "related courses",
        "relationship", "depends on"
    ]

    # Database
    database_words = [
        "history", "average", "assessment",
        "clicks", "activity", "registered",
        "how many", "list my courses"
    ]

    def contains_any(words):
        return any(re.search(r"\b" + re.escape(word) + r"\b", text) for word in words)

    for words, route, reason in [
        (graph_words, "neo4j", "Course relationships or prerequisites."),
        (database_words, "database", "Student records or analytics."),
        (rag_words, "rag", "Educational materials."),
        (ml_words, "ml", "Academic prediction or improvement.")
    ]:
        if contains_any(words):
            return {"route": route, "reason": reason, "confidence": 0.95}

    return {
        "route": "unknown",
        "reason": "The question does not match an available service.",
        "confidence": 0.0
    }


def find_course(question):

    text = question.lower()

    for course in COURSES:
        if course.lower() in text:
            return course

    return None


def generate_recommendations(student_id, module=None,
                             presentation=None):

    import pandas as pd
    from pathlib import Path

    data_path = (
        Path(__file__).resolve().parent
        / "data"
        / "processed_features.csv"
    )

    data = pd.read_csv(data_path)

    student = data[
        data["id_student"] == int(student_id)
    ]

    if module:
        student = student[
            student["code_module"] == module
        ]

    if presentation:
        student = student[
            student["code_presentation"] == presentation
        ]

    if student.empty:
        return []

    row = student.iloc[0]

    recommendations = []

    if row.get("missed_assessments", 0) > 0:
        recommendations.append("Check assessments without a current submission, including any exemptions, with your tutor.")
    elif row["assessment_count"] == 0:
        recommendations.append("Check whether any assessments are currently available.")

    if pd.notna(row["average_score"]) and row["average_score"] < 50:
        recommendations.append("Review low-scoring assessments with your tutor.")

    if row.get("days_since_last_activity", 0) >= 7:
        recommendations.append("Resume regular engagement with online course materials.")

    if row.get("activity_rate", 0) < 0.2:
        recommendations.append("Create a regular weekly study schedule.")

    if row.get("activity_trend", 0) < -0.5:
        recommendations.append("Review barriers that may be reducing your recent study activity.")

    if not recommendations:
        recommendations.append(
            "Maintain your current study activity and continue "
            "reviewing course materials."
        )

    return list(dict.fromkeys(recommendations))


def execute_question(
    question,
    student_id=None,
    module=None,
    presentation=None
):

    routing = classify_question(question)

    route = routing["route"]

    if route == "ml":

        if student_id is None:
            return {
                "route": "ML Prediction",
                "answer": (
                    "Please provide your student_id to "
                    "perform a real prediction."
                ),
                "reason": routing["reason"]
            }

        prediction = predict_student(
            student_id,
            module,
            presentation
        )

        recommendations = generate_recommendations(
            student_id,
            prediction["module"],
            prediction["presentation"]
        )

        if prediction["risk_level"] == "High":
            recommendations.insert(0, "Consider contacting your tutor to discuss a personalized support plan.")

        return {
            "route": "ML Prediction",
            "answer": prediction,
            "explanation": (
                f"The {prediction['model_name']} model predicts academic outcomes "
                f"at day {prediction['cutoff_day']}. A separate "
                f"{prediction['risk_model_name']} model estimates academic risk."
            ),
            "recommendations": recommendations,
            "reason": routing["reason"]
        }

    if route == "rag":

        result = search_documents(question)

        return {
            **result,
            "reason": routing["reason"]
        }

    if route == "neo4j":

        course = find_course(question)

        if not course:
            return {
                "route": "Neo4j Knowledge Graph",
                "answer": (
                    "Please specify a supported course: "
                    + ", ".join(COURSES)
                )
            }

        graph = KnowledgeGraph()

        try:
            graph.connect()

            if "prerequisite" in question.lower():
                results = graph.get_prerequisites(course)

                answer = {
                    "course": course,
                    "prerequisites": results
                }

            else:
                results = graph.get_related_courses(course)

                answer = {
                    "course": course,
                    "related_courses": results
                }

            return {
                "route": "Neo4j Knowledge Graph",
                "answer": answer,
                "reason": routing["reason"]
            }

        finally:
            graph.close()

    if route == "database":

        if student_id is None:
            return {
                "route": "Database Query",
                "answer": (
                    "Please provide student_id to access "
                    "student records."
                )
            }

        text = question.lower()

        if "average" in text:
            result = get_student_average(student_id, module, presentation)

        elif "click" in text or "activity" in text:
            result = get_student_activity(student_id, module, presentation)

        else:
            result = get_student_history(student_id, module, presentation)

        return {
            "route": "Database Query",
            "answer": result,
            "reason": routing["reason"]
        }

    return {
        "route": "Unknown",
        "answer": (
            "I could not determine the correct service. "
            "Please ask about academic performance, study "
            "materials, prerequisites, or student records."
        ),
        "reason": routing["reason"]
    }


if __name__ == "__main__":

    question = input("Ask Student Advisor: ")

    student_id = input(
        "Student ID (press Enter to skip): "
    ).strip()

    try:
        result = execute_question(
            question,
            student_id or None
        )

        print(result)

    except Exception as error:
        print("Service error:", str(error))
