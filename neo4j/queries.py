#!/usr/bin/env python3
"""Neo4j Graph Database Module for Student Performance Advisor."""
from neo4j import GraphDatabase
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()


class StudentGraphDatabase:
    """Manage Neo4j graph database for student relationships."""
    
    def __init__(self, uri=None, user=None, password=None):
        """Initialize connection to Neo4j."""
        self.uri = uri or os.getenv('NEO4J_URI', 'bolt://localhost:7687')
        self.user = user or os.getenv('NEO4J_USER', 'neo4j')
        self.password = password or os.getenv('NEO4J_PASSWORD', 'password')
        self.driver = None
    
    def connect(self):
        """Create connection to Neo4j."""
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        return self.driver
    
    def close(self):
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
    
    def create_student_nodes(self, df):
        """Create student nodes from dataframe."""
        with self.driver.session() as session:
            for _, row in df.iterrows():
                session.write_transaction(
                    self._create_student_node,
                    row['student_id'],
                    row['department'],
                    row['final_grade'],
                    row['gpa_sem1'],
                    row['gpa_sem2']
                )
    
    @staticmethod
    def _create_student_node(tx, student_id, department, final_grade, gpa_sem1, gpa_sem2):
        """Create a student node in Neo4j."""
        tx.run(
            """
            MERGE (s:Student {student_id: $student_id})
            SET s.department = $department,
                s.final_grade = $final_grade,
                s.gpa_sem1 = $gpa_sem1,
                s.gpa_sem2 = $gpa_sem2,
                s.created_at = timestamp()
            """,
            student_id=student_id,
            department=department,
            final_grade=final_grade,
            gpa_sem1=gpa_sem1,
            gpa_sem2=gpa_sem2
        )
    
    def create_department_relationships(self):
        """Create department collaboration relationships."""
        with self.driver.session() as session:
            session.write_transaction(self._create_dept_rels)
    
    @staticmethod
    def _create_dept_rels(tx):
        """Create relationships between similar departments."""
        tx.run(
            """
            MATCH (s1:Student), (s2:Student)
            WHERE s1.department = s2.department AND s1.student_id <> s2.student_id
            MERGE (s1)-[:SIMILAR_DEPARTMENT]->(s2)
            """
        )
    
    def find_top_students(self, department=None, top_n=10):
        """Find top performing students."""
        with self.driver.session() as session:
            if department:
                result = session.read_transaction(
                    self._top_students_by_dept,
                    department,
                    top_n
                )
            else:
                result = session.read_transaction(self._top_students, top_n)
            return result
    
    @staticmethod
    def _top_students(tx, top_n):
        """Get top students by final grade."""
        result = tx.run(
            """
            MATCH (s:Student)
            RETURN s.student_id AS student_id, 
                   s.department AS department,
                   s.final_grade AS final_grade,
                   s.gpa_sem1 AS gpa_sem1,
                   s.gpa_sem2 AS gpa_sem2
            ORDER BY s.final_grade DESC
            LIMIT $top_n
            """,
            top_n=top_n
        )
        return [dict(record) for record in result]
    
    @staticmethod
    def _top_students_by_dept(tx, department, top_n):
        """Get top students by department and final grade."""
        result = tx.run(
            """
            MATCH (s:Student)
            WHERE s.department = $department
            RETURN s.student_id AS student_id,
                   s.department AS department,
                   s.final_grade AS final_grade,
                   s.gpa_sem1 AS gpa_sem1,
                   s.gpa_sem2 AS gpa_sem2
            ORDER BY s.final_grade DESC
            LIMIT $top_n
            """,
            department=department,
            top_n=top_n
        )
        return [dict(record) for record in result]
    
    def get_student_patterns(self, min_grade=3.0):
        """Find patterns among high-performing students."""
        with self.driver.session() as session:
            result = session.read_transaction(
                self._student_patterns,
                min_grade
            )
            return result
    
    @staticmethod
    def _student_patterns(tx, min_grade):
        """Analyze patterns of high-performing students."""
        result = tx.run(
            """
            MATCH (s:Student)
            WHERE s.final_grade >= $min_grade
            RETURN s.department, 
                   avg(s.final_grade) AS avg_grade,
                   count(s) AS student_count
            GROUP BY s.department
            ORDER BY avg_grade DESC
            """,
            min_grade=min_grade
        )
        return [dict(record) for record in result]
    
    def predict_dropout_risk(self):
        """Identify students at risk of poor performance."""
        with self.driver.session() as session:
            result = session.read_transaction(self._risk_students)
            return result
    
    @staticmethod
    def _risk_students(tx):
        """Find students with low GPA potential."""
        result = tx.run(
            """
            MATCH (s:Student)
            WHERE s.gpa_sem1 < 2.0 OR s.final_grade < 2.0
            RETURN s.student_id AS student_id,
                   s.department,
                   s.gpa_sem1,
                   s.gpa_sem2,
                   s.final_grade
            ORDER BY s.final_grade ASC
            """
        )
        return [dict(record) for record in result]


def load_data_to_graph(csv_path, uri=None, user=None, password=None):
    """Load dataset from CSV into Neo4j."""
    df = pd.read_csv(csv_path)
    
    sgdb = StudentGraphDatabase(uri, user, password)
    sgdb.connect()
    
    try:
        sgdb.create_student_nodes(df)
        sgdb.create_department_relationships()
        print(f"Loaded {len(df)} students into Neo4j")
    finally:
        sgdb.close()


if __name__ == '__main__':
    load_data_to_graph('../../data/dataset.csv')
