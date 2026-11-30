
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
