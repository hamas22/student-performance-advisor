#!/usr/bin/env python3
"""Tools module for Student Performance Advisor LangGraph agent."""
from typing import Dict, Any, Optional
import os
import pandas as pd
import numpy as np
import pickle
import json
from langchain.tools import BaseTool
from pydantic import BaseModel, Field, ConfigDict


# Load model
MODEL_PATH = '../Ml/model.pkl'
model_data = None


def load_model():
    """Load the trained model."""
    global model_data
    if model_data is None:
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
    return model_data


class PredictionInput(BaseModel):
    """Input schema for prediction tool."""
    student_data: Dict[str, Any] = Field(..., description="Student features dict")


class PredictionTool(BaseTool):
    """Tool for predicting student performance."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = "predict_performance"
    description: str = "Predict student final grade based on academic history and demographics"
    args_schema: type[BaseModel] = PredictionInput
    
    def _run(self, student_data: Dict[str, Any]) -> str:
        """Run prediction for student."""
        model = load_model()
        
        df = pd.DataFrame([student_data])
        encoders = model['encoders']
        features = model['features']
        scaler = model['scaler']
        pred_model = model['model']
        
        for col, le in encoders.items():
            if col in df.columns:
                df[col] = df[col].apply(lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else -1)
        
        X = df[features].values
        X_scaled = scaler.transform(X)
        prediction = pred_model.predict(X_scaled)[0]
        
        return json.dumps({
            'predicted_grade': float(prediction),
            'risk_level': 'High' if prediction < 2.0 else 'Medium' if prediction < 3.0 else 'Low'
        })


class RiskAssessmentInput(BaseModel):
    """Input for risk assessment tool."""
    gpa_sem1: float = Field(..., description="Semester 1 GPA")
    gpa_sem2: float = Field(..., description="Semester 2 GPA")
    attendance_rate: Optional[float] = Field(None, description="Attendance rate (0-1)")


class RiskAssessmentTool(BaseTool):
    """Tool for assessing dropout risk."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = "assess_risk"
    description: str = "Assess risk of poor academic performance or dropout"
    args_schema: type[BaseModel] = RiskAssessmentInput
    
    def _run(self, gpa_sem1: float, gpa_sem2: float, attendance_rate: Optional[float] = None) -> str:
        """Assess academic risk."""
        avg_gpa = (gpa_sem1 + gpa_sem2) / 2
        
        if avg_gpa < 2.0:
            risk = "Very High"
            recommendation = "Immediate academic intervention required"
        elif avg_gpa < 2.5:
            risk = "High"
            recommendation = "Consider additional tutoring or support"
        elif avg_gpa < 3.0:
            risk = "Medium"
            recommendation = "Monitor progress closely"
        else:
            risk = "Low"
            recommendation = "Student performing well"
        
        return json.dumps({
            'risk_level': risk,
            'average_gpa': avg_gpa,
            'recommendation': recommendation
        })


class RecommendationInput(BaseModel):
    """Input for recommendation tool."""
    department: str = Field(..., description="Student's department")
    current_gpa: float = Field(..., description="Current GPA")
    interests: Optional[list] = Field(None, description="Student's interests")


class RecommendationTool(BaseTool):
    """Tool for academic recommendations."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = "recommendations"
    description: str = "Generate academic recommendations based on student profile"
    args_schema: type[BaseModel] = RecommendationInput
    
    def _run(self, department: str, current_gpa: float, interests: Optional[list] = None) -> str:
        """Generate academic recommendations."""
        recommendations = []
        
        if current_gpa < 2.0:
            recommendations.append("Enroll in academic support workshops")
            recommendations.append("Meet with academic advisor weekly")
        elif current_gpa < 3.0:
            recommendations.append("Join study groups in your department")
            recommendations.append("Utilize campus tutoring services")
        
        if interests:
            recommendations.append(f"Explore {', '.join(interests)} related clubs/organizations")
        
        recommendations.extend([
            "Maintain consistent study schedule",
            "Attend all lectures and sessions",
            "Form study groups with classmates"
        ])
        
        return json.dumps({
            'recommendations': recommendations,
            'department_resources': f"{department} department offers specialized support"
        })


# Export tools


# ============================================================================
# CHROMADB TOOL
# ============================================================================

class ResourceSearchInput(BaseModel):
    """Input for resource search tool."""
    query: str = Field(..., description="Search query for academic resources")
    n_results: int = Field(5, description="Number of results to return")


class ResourceSearchTool(BaseTool):
    """Tool for searching academic resources in ChromaDB."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = "search_resources"
    description: str = "Search for academic resources and study guides using semantic search"
    args_schema: type[BaseModel] = ResourceSearchInput
    
    def _run(self, query: str, n_results: int = 5) -> str:
        """Search ChromaDB for relevant resources."""
        try:
            import chromadb
            db_path = os.getenv('CHROMA_DB_PATH', './chromadb_data')
            
            if not os.path.exists(db_path):
                return json.dumps({"error": "ChromaDB not initialized", "documents": [], "success": False})
            
            client = chromadb.PersistentClient(path=db_path)
            
            try:
                collection = client.get_collection(name="student_documents")
            except:
                return json.dumps({"error": "No student_documents collection found", "documents": [], "success": False})
            
            results = collection.query(query_texts=[query], n_results=n_results)
            
            documents = []
            for doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
                documents.append({
                    "document": doc[:500] + "..." if len(doc) > 500 else doc,
                    "metadata": meta,
                    "distance": dist
                })
            
            return json.dumps({"query": query, "documents": documents, "success": True})
        except Exception as e:
            return json.dumps({"error": f"ChromaDB error: {str(e)}", "documents": [], "success": False})


# ============================================================================
# NEO4J TOOLS
# ============================================================================

class GraphSearchInput(BaseModel):
    """Input for graph search tool."""
    node_type: str = Field("Student", description="Type of node to search")
    property_name: str = Field("", description="Property to filter by")
    property_value: str = Field("", description="Value to match")
    limit: int = Field(10, description="Maximum number of results")


class Neo4jSearchTool(BaseTool):
    """Tool for searching Neo4j graph database."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = "search_graph"
    description: str = "Search the Neo4j knowledge graph for students, courses, topics, and relationships"
    args_schema: type[BaseModel] = GraphSearchInput
    
    def _run(self, node_type="Student", property_name="", property_value="", limit=10) -> str:
        """Search Neo4j graph database."""
        try:
            from neo4j import GraphDatabase
            from dotenv import load_dotenv
            load_dotenv()
            
            uri = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
            user = os.getenv('NEO4J_USER', 'neo4j')
            password = os.getenv('NEO4J_PASSWORD', 'password')
            
            driver = GraphDatabase.driver(uri, auth=(user, password))
            
            try:
                with driver.session() as session:
                    result = session.run("MATCH (n) RETURN n LIMIT $limit", limit=limit)
                    records = [dict(r) for r in result]
            finally:
                driver.close()
            
            return json.dumps({"results": records, "type": node_type, "success": True})
        except Exception as e:
            return json.dumps({"error": f"Neo4j error: {str(e)}", "results": [], "success": False})


class PrerequisitesTool(BaseTool):
    """Tool for finding course prerequisites."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = "find_prerequisites"
    description: str = "Find prerequisites and dependencies for courses or topics"
    args_schema: type[BaseModel] = GraphSearchInput
    
    def _run(self, node_type="Course", property_name="course_id", property_value="", limit=10) -> str:
        """Find prerequisites from Neo4j graph."""
        try:
            from neo4j import GraphDatabase
            from dotenv import load_dotenv
            load_dotenv()
            
            uri = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
            user = os.getenv('NEO4J_USER', 'neo4j')
            password = os.getenv('NEO4J_PASSWORD', 'password')
            
            driver = GraphDatabase.driver(uri, auth=(user, password))
            
            try:
                with driver.session() as session:
                    result = session.run(
                        "MATCH (c:Course {property_name: $property_value}) OPTIONAL MATCH (c)<-[:REQUIRES]-(p:Course) RETURN c, collect(p) as prerequisites LIMIT $limit",
                        property_value=property_value, limit=limit
                    )
                    records = [dict(r) for r in result]
            finally:
                driver.close()
            
            if not records or not records[0].get('c'):
                return json.dumps({"error": "Course not found", "success": False})
            
            return json.dumps({"prerequisites": records, "success": True})
        except Exception as e:
            return json.dumps({"error": str(e), "prerequisites": [], "success": False})
tools = [PredictionTool(), RiskAssessmentTool(), RecommendationTool(), ResourceSearchTool(), Neo4jSearchTool(), PrerequisitesTool()]
