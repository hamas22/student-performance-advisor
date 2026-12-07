"""Neo4j setup script: creates the course knowledge graph and verifies it.

Run before first use (or after resetting the database):

    python neo4j_setup.py

Reads NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD from the .env file.
Creates uniqueness constraints, then merges courses, topics, resources and
their relationships (PREREQUISITE_FOR, RELATED_TO, COVERS, SUPPORTS).
"""

from graph import KnowledgeGraph, URI, USERNAME


def main():
    print(f"Connecting to Neo4j at {URI} as {USERNAME} ...")
    graph = KnowledgeGraph()
    try:
        result = graph.initialize()
        print(result)

        print("\nVerification:")
        print("  Prerequisites for Machine Learning:",
              [record["prerequisite"]
               for record in graph.get_prerequisites("Machine Learning")])
        print("  Topics for Machine Learning:",
              graph.get_topics("Machine Learning"))
        print("  Resources for Statistics:",
              [record["resource"]
               for record in graph.get_resources("Statistics")])
        print("  Related courses for Python:",
              graph.get_related_courses("Python"))

        print("\nKnowledge graph is ready.")
    except RuntimeError as error:
        print(f"Setup failed: {error}")
        raise SystemExit(1)
    finally:
        graph.close()


if __name__ == "__main__":
    main()
