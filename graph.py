
import os

from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

URI = os.getenv(
    "NEO4J_URI",
    "bolt://localhost:7687"
)

USERNAME = os.getenv(
    "NEO4J_USER",
    "neo4j"
)

PASSWORD = os.getenv(
    "NEO4J_PASSWORD",
    ""
)


class KnowledgeGraph:

    def __init__(self):
        self.driver = None

    def connect(self):

        if not PASSWORD:
            raise RuntimeError(
                "Neo4j password is missing in .env"
            )

        try:
            self.driver = GraphDatabase.driver(
                URI,
                auth=(USERNAME, PASSWORD)
            )

            self.driver.verify_connectivity()

            return True

        except Exception:
            if self.driver:
                self.driver.close()

            self.driver = None

            raise RuntimeError(
                "Neo4j is unavailable. "
                "Check that Neo4j is running and credentials are correct."
            ) from None

    def close(self):

        if self.driver:
            self.driver.close()
            self.driver = None

    def initialize(self):

        if not self.driver:
            self.connect()

        queries = [

            """
            CREATE CONSTRAINT course_name IF NOT EXISTS
            FOR (c:Course)
            REQUIRE c.name IS UNIQUE
            """,

            """
            CREATE CONSTRAINT skill_name IF NOT EXISTS
            FOR (s:Skill)
            REQUIRE s.name IS UNIQUE
            """,

            """
            CREATE CONSTRAINT topic_name IF NOT EXISTS
            FOR (t:Topic)
            REQUIRE t.name IS UNIQUE
            """,

            """
            CREATE CONSTRAINT resource_name IF NOT EXISTS
            FOR (r:Resource)
            REQUIRE r.name IS UNIQUE
            """,

            """
            MERGE (python:Course {name: 'Python'})
            MERGE (statistics:Course {name: 'Statistics'})
            MERGE (linear:Course {name: 'Linear Algebra'})
            MERGE (ml:Course {name: 'Machine Learning'})
            MERGE (dl:Course {name: 'Deep Learning'})

            MERGE (python)-[:PREREQUISITE_FOR]->(ml)
            MERGE (statistics)-[:PREREQUISITE_FOR]->(ml)
            MERGE (linear)-[:PREREQUISITE_FOR]->(ml)

            MERGE (ml)-[:PREREQUISITE_FOR]->(dl)

            MERGE (python)-[:RELATED_TO]->(statistics)
            MERGE (statistics)-[:RELATED_TO]->(linear)

            MERGE (functions:Topic {name: 'Functions'})
            MERGE (descriptive:Topic {name: 'Descriptive Statistics'})
            MERGE (supervised:Topic {name: 'Supervised Learning'})
            MERGE (evaluation:Topic {name: 'Model Evaluation'})
            MERGE (networks:Topic {name: 'Neural Networks'})

            MERGE (python)-[:COVERS]->(functions)
            MERGE (statistics)-[:COVERS]->(descriptive)
            MERGE (ml)-[:COVERS]->(supervised)
            MERGE (ml)-[:COVERS]->(evaluation)
            MERGE (dl)-[:COVERS]->(networks)

            MERGE (py_basics:Resource {name: 'python_basics.txt', kind: 'study guide'})
            MERGE (py_functions:Resource {name: 'python_functions.txt', kind: 'study guide'})
            MERGE (stats_doc:Resource {name: 'statistics.txt', kind: 'study guide'})
            MERGE (ml_doc:Resource {name: 'machine_learning.txt', kind: 'study guide'})

            MERGE (py_basics)-[:SUPPORTS]->(python)
            MERGE (py_functions)-[:SUPPORTS]->(python)
            MERGE (stats_doc)-[:SUPPORTS]->(statistics)
            MERGE (ml_doc)-[:SUPPORTS]->(ml)
            """
        ]

        with self.driver.session() as session:
            for query in queries:
                session.run(query).consume()

        return {
            "status": "success",
            "message": "Knowledge graph initialized."
        }

    def get_prerequisites(self, course_name):

        if not self.driver:
            self.connect()

        query = """
        MATCH (prerequisite:Course)-[:PREREQUISITE_FOR]->
              (course:Course {name: $name})

        RETURN prerequisite.name AS prerequisite,
               course.name AS course
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                name=course_name
            )

            return [dict(record) for record in result]

    def get_related_courses(self, course_name):

        if not self.driver:
            self.connect()

        query = """
        MATCH (course:Course {name: $name})
              -[:RELATED_TO]-(related:Course)

        RETURN DISTINCT related.name AS course
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                name=course_name
            )

            return [record["course"] for record in result]

    def get_topics(self, course_name):

        if not self.driver:
            self.connect()

        query = """
        MATCH (course:Course {name: $name})-[:COVERS]->(topic:Topic)
        RETURN topic.name AS topic
        ORDER BY topic.name
        """

        with self.driver.session() as session:
            result = session.run(query, name=course_name)
            return [record["topic"] for record in result]

    def get_resources(self, course_name):

        if not self.driver:
            self.connect()

        query = """
        MATCH (resource:Resource)-[:SUPPORTS]->(course:Course {name: $name})
        RETURN resource.name AS resource, resource.kind AS kind
        ORDER BY resource.name
        """

        with self.driver.session() as session:
            result = session.run(query, name=course_name)
            return [dict(record) for record in result]

    def query_course(self, course_name, info):

        kind = (info or "").strip().lower()
        if kind in ("prerequisite", "prerequisites"):
            return {
                "course": course_name,
                "prerequisites": self.get_prerequisites(course_name),
            }
        if kind in ("related", "related courses", "related_courses"):
            return {
                "course": course_name,
                "related_courses": self.get_related_courses(course_name),
            }
        if kind in ("topic", "topics"):
            return {
                "course": course_name,
                "topics": self.get_topics(course_name),
            }
        if kind in ("resource", "resources", "learning resources"):
            return {
                "course": course_name,
                "resources": self.get_resources(course_name),
            }
        return {
            "error": "info must be prerequisites, topics, resources, or related.",
            "course": course_name,
        }


if __name__ == "__main__":

    graph = KnowledgeGraph()

    try:
        print(graph.initialize())

        print(
            "Prerequisites:",
            graph.get_prerequisites("Machine Learning")
        )

        print(
            "Related courses:",
            graph.get_related_courses("Python")
        )

    except RuntimeError as error:
        print(error)

    finally:
        graph.close()
