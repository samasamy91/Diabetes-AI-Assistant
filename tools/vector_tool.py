
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "artifacts" / "chroma_db"


# Initialize embedding function
embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)


# Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)


# Load existing collection
collection = client.get_collection(
    name="diabetes_knowledge",
    embedding_function=embedding_function
)


# Vector search tool
def search_diabetes_knowledge(query: str, top_k: int = 3):

    if not isinstance(query, str) or not query.strip():
        return {
            "success": False,
            "error": "Query cannot be empty.",
            "results": []
        }

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        return {
            "success": False,
            "error": "top_k must be a positive integer.",
            "results": []
        }

    try:
        count = collection.count()

        if count == 0:
            return {
                "success": False,
                "error": "Knowledge base is empty.",
                "results": []
            }

        response = collection.query(
            query_texts=[query.strip()],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"]
        )

        passages = []

        for i, text in enumerate(response["documents"][0]):

            metadata = response["metadatas"][0][i]

            passages.append({
                "text": text,
                "source": metadata.get("source", "Unknown"),
                "chunk_id": metadata.get("chunk_id"),
                "distance": response["distances"][0][i]
            })

        return {
            "success": True,
            "query": query,
            "results": passages
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e),
            "results": []
        }
