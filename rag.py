
from pathlib import Path

import chromadb


BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "student_learning_materials"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def get_collection():
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def split_text(text):
    chunks = []

    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        chunks.append(text[start:end])

        if end == len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def ingest_documents():
    files = list(DOCUMENTS_DIR.rglob("*.txt"))

    if not files:
        raise FileNotFoundError(
            "No .txt documents found in data/documents."
        )

    collection = get_collection()

    documents = []
    ids = []
    metadatas = []

    for file_path in files:

        content = file_path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            continue

        chunks = split_text(content)

        for index, chunk in enumerate(chunks):

            chunk_id = (
                f"{file_path.relative_to(DOCUMENTS_DIR)}"
                f"_{index}"
            )

            documents.append(chunk)

            ids.append(chunk_id)

            metadatas.append({
                "source": str(
                    file_path.relative_to(DOCUMENTS_DIR)
                ),
                "chunk": index
            })

    if not documents:
        raise ValueError("All documents are empty.")

    # Replace previous versions of these documents.
    for file_path in files:
        source = str(
            file_path.relative_to(DOCUMENTS_DIR)
        )

        collection.delete(
            where={"source": source}
        )

    # Chroma handles embedding generation automatically.
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    return {
        "status": "success",
        "documents": len(files),
        "chunks": len(documents)
    }


def search_documents(question, top_k=3):
    collection = get_collection()

    if collection.count() == 0:
        raise RuntimeError(
            "ChromaDB is empty. Run python rag.py ingest first."
        )

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count())
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):
        retrieved.append({
            "content": document,
            "source": metadata["source"],
            "distance": round(float(distance), 4)
        })

    if not retrieved:
        return {
            "answer": (
                "I could not find reliable information "
                "in the available study materials."
            ),
            "sources": [],
            "route": "RAG Search"
        }

    # Extractive response: only show retrieved content.
    answer = "\n\n".join(
        item["content"] for item in retrieved
    )

    return {
        "answer": answer,
        "sources": list(dict.fromkeys(
            item["source"] for item in retrieved
        )),
        "retrieved_chunks": retrieved,
        "route": "RAG Search"
    }


if __name__ == "__main__":

    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        try:
            result = ingest_documents()
            print(result)
        except Exception as error:
            print("Ingestion failed:", error)

    elif len(sys.argv) > 1 and sys.argv[1] == "search":
        question = " ".join(sys.argv[2:])

        try:
            print(search_documents(question))
        except Exception as error:
            print("Search failed:", error)

    else:
        print("Commands:")
        print("python rag.py ingest")
        print('python rag.py search "Python functions"')
