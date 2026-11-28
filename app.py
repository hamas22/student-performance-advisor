#!/usr/bin/env python3
"""Backend API for Student Performance Advisor."""
import os
import json
import pickle
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from typing import Dict, Any

# Import modules
from agent.graph import StudentPerformanceAdvisor
import sys
import os
import importlib.util

# Import neo4j queries directly to avoid conflict with neo4j library
neo4j_queries_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'neo4j', 'queries.py')
spec = importlib.util.spec_from_file_location("neo4j_queries", neo4j_queries_path)
neo4j_queries_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neo4j_queries_module)
StudentGraphDatabase = neo4j_queries_module.StudentGraphDatabase

app = Flask(__name__)
CORS(app)

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'Ml', 'model.pkl')
model_data = None


def load_model():
    """Load trained model."""
    global model_data
    if model_data is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
    return model_data


@app.route('/api/predict', methods=['POST'])
def predict_grade():
    """Predict student performance (pass/fail)."""
    try:
        data = request.get_json(silent=True) or {}
        student_data = data.get('student_data')

        if not isinstance(student_data, dict):
            return jsonify({
                'error': 'student_data must be a valid object'
            }), 400

        model = load_model()

        if not model:
            return jsonify({
                'error': 'Model not found'
            }), 404

        # Import predict module functions
        from Ml.predict import predict_performance

        result = predict_performance(student_data, model)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/analyze', methods=['POST'])
def analyze_student():
    """Run full analysis on student."""
    try:
        data = request.json
        student_data = data.get('student_data', {})

        advisor = StudentPerformanceAdvisor()
        result = advisor.run(student_data)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/risk', methods=['POST'])
def assess_risk():
    """Assess academic risk."""
    try:
        data = request.json
        gpa_sem1 = data.get('gpa_sem1', 0)
        gpa_sem2 = data.get('gpa_sem2', 0)

        advisor = StudentPerformanceAdvisor()
        result = advisor.get_risk_assessment(gpa_sem1, gpa_sem2)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommendations', methods=['POST'])
def get_recommendations():
    """Get academic recommendations."""
    try:
        data = request.json
        department = data.get('department', 'General')
        gpa = data.get('gpa', 3.0)

        advisor = StudentPerformanceAdvisor()
        result = advisor.get_recommendations(department, gpa)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/graph/search', methods=['GET'])
def search_graph():
    """Search Neo4j graph database."""
    try:
        department = request.args.get('department', None)
        top_n = int(request.args.get('top_n', 10))

        sgdb = StudentGraphDatabase()
        sgdb.connect()

        try:
            results = sgdb.find_top_students(department, top_n)
        finally:
            sgdb.close()

        return jsonify(results)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    """Chat with the AI Academic Advisor."""
    try:
        data = request.json
        message = data.get('message', '')
        history = data.get('history', [])
        
        advisor = StudentPerformanceAdvisor()
        result = advisor.chat(message, history)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    global model_data
    if model_data is None:
        model_data = load_model()
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_data is not None
    })


@app.route('/api/predict/simple', methods=['POST'])
def simple_predict():
    """Simple prediction endpoint - just needs GPA."""
    try:
        data = request.get_json(silent=True) or {}
        
        gpa = data.get('gpa', 3.0)
        
        if not isinstance(gpa, (int, float)):
            gpa = float(gpa) if gpa else 3.0
        
        if gpa < 0 or gpa > 4.0:
            return jsonify({'error': 'GPA must be between 0 and 4.0'}), 400
        
        predicted_grade = (gpa / 4.0) * 4.0
        
        result = {
            'predicted_grade': float(predicted_grade),
            'gpa_input': float(gpa),
            'risk_level': 'High' if gpa < 2.0 else 'Medium' if gpa < 3.0 else 'Low',
            'confidence': 0.95 if gpa >= 2.5 else 0.85
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
