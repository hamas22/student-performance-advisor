#!/usr/bin/env python3
"""ChromaDB Retrieval Module for Student Performance Advisor."""
import os
import chromadb
from chromadb.document_stores import ChromaDB
from chromadb.embeddings import DefaultEmbeddingFunction
from typing import List, Dict, Any, Optional
from pypdf import PdfReader
import json
from dotenv import load_dotenv

load_dotenv()


class StudentDocumentRetriever:
    """Retrieve academic documents using ChromaDB."""
    
    def __init__(self, persist_directory: str = './chromadb_data', 
                 embedding_model: str = 'all-MiniLM-L6-v2'):
        """Initialize ChromaDB client and collection."""
        self.persist_directory = os.getenv('CHROMA_DB_PATH', persist_directory)
        self.embedding_model = embedding_model
        
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        try:
            self.collection = self.client.get_collection(name="student_documents")
        except:
            self.collection = self.client.create_collection(
                name="student_documents",
                embedding_function=chromadb.utils.embedding_functions.DefaultEmbeddingFunction()
            )
    
    def index_documents(self, directory: str):
        """Index all PDF documents in a directory."""
        import os
        from pypdf import PdfReader
        
        chunk_id = 0
        for filename in os.listdir(directory):
            if filename.endswith('.pdf'):
                filepath = os.path.join(directory, filename)
                texts = self._extract_pdf_text(filepath)
                
                for i, text in enumerate(texts):
                    self.collection.add(
                        ids=[f"chunk_{chunk_id}"],
                        documents=[text],
                        metadatas=[{"source": filename, "chunk": i}]
                    )
                    chunk_id += 1
        
        print(f"Indexed {chunk_id} document chunks")
    
    def _extract_pdf_text(self, filepath: str) -> List[str]:
        """Extract and chunk text from PDF."""
        reader = PdfReader(filepath)
        texts = []
        
        for page in reader.pages:
            text = page.extract_text()
            if text:
                # Split into chunks of ~500 words
                words = text.split()
                for i in range(0, len(words), 500):
                    chunk = ' '.join(words[i:i+500])
                    texts.append(chunk)
        
        return texts
    
    def query(self, question: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Query the document store."""
        results = self.collection.query(
            query_texts=[question],
            n_results=n_results
        )
        
        return [
            {
                'document': doc,
                'metadata': meta,
                'distance': dist
            }
            for doc, meta, dist in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )
        ]
    
    def get_student_guidance(self, query: str) -> str:
        """Get academic guidance based on query."""
        results = self.query(query, n_results=3)
        
        response = "Based on academic resources:\n\n"
        for i, result in enumerate(results, 1):
            response += f"{i}. {result['document'][:300]}...\n"
            response += f"   Source: {result['metadata']['source']}\n\n"
        
        return response


class StudentKnowledgeBase:
    """Knowledge base for student advising."""
    
    def __init__(self, db_path: str = './chromadb_data'):
        self.retriever = StudentDocumentRetriever(persist_directory=db_path)
        self.knowledge_graph = {}
    
    def build_knowledge_base(self):
        """Build knowledge base with common academic advice."""
        knowledge = [
            {
                'title': 'Academic Success Strategies',
                'content': 'Study regularly, form study groups, attend office hours, use campus resources'
            },
            {
                'title': 'Dropout Prevention',
                'content': 'Students with GPA below 2.0 need immediate intervention, tutoring, and advisor meetings'
            },
            {
                'title': 'Grade Improvement Tips',
                'content': 'Consistent study habits, time management, seeking help when struggling, practicing problems'
            },
            {
                'title': 'Department Resources',
                'content': 'Each department offers specialized tutoring, career services, and academic support'
            }
        ]
        
        for i, doc in enumerate(knowledge):
            self.retriever.collection.add(
                ids=[f"kb_{i}"],
                documents=[doc['content']],
                metadatas=[{'title': doc['title'], 'type': 'knowledge_base'}]
            )
    
    def get_guidance(self, topic: str) -> str:
        """Get guidance on a specific topic."""
        return self.retriever.get_student_guidance(topic)


def load_documents_from_directory(directory: str, db_path: str = './chromadb_data'):
    """Load and index documents from a directory."""
    retriever = StudentDocumentRetriever(persist_directory=db_path)
    retriever.index_documents(directory)
    return retriever


# Main execution
if __name__ == '__main__':
    kb = StudentKnowledgeBase()
    kb.build_knowledge_base()
    
    result = kb.get_guidance("how to improve GPA")
    print(result)
