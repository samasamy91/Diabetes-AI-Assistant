
# ==========================================
# Diabetes Vector Database Builder
# ==========================================

from pathlib import Path

import chromadb

from chromadb.utils import embedding_functions


# ==========================================
# 1. Project Paths and Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

CHROMA_DIR = PROJECT_ROOT / "artifacts" / "chroma_db"

COLLECTION_NAME = "diabetes_knowledge"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100


# ==========================================
# 2. Load Documents
# ==========================================

def load_documents():

    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {DOCUMENTS_DIR}"
        )

    documents = []

    for file_path in sorted(
        DOCUMENTS_DIR.glob("*.txt")
    ):

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            content = file.read()

        if content.strip():

            documents.append({
                "text": content,
                "source": file_path.name
            })

    if not documents:
        raise ValueError(
            "No valid text documents found. "
            "Check data/documents/."
        )

    print("\n========== DOCUMENT LOADING ==========")

    print("Number of documents loaded:", len(documents))

    for document in documents:
        print("-", document["source"])

    return documents


# ==========================================
# 3. Split Documents into Chunks
# ==========================================

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative "
            "and smaller than chunk size."
        )

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# 4. Process All Documents
# ==========================================

def create_chunks(documents):

    all_chunks = []

    for document in documents:

        chunks = split_text(
            document["text"]
        )

        for index, chunk in enumerate(chunks):

            all_chunks.append({

                "text": chunk,

                "source": document["source"],

                "chunk_id": index

            })

    print("\n========== CHUNKING ==========")

    print("Chunk size:", CHUNK_SIZE)
    print("Chunk overlap:", CHUNK_OVERLAP)

    print("Total chunks:", len(all_chunks))

    return all_chunks


# ==========================================
# 5. Initialize Embedding Model
# ==========================================

def initialize_embedding_function():

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    )

    print("\nEmbedding model initialized successfully!")

    return embedding_function


# ==========================================
# 6. Create ChromaDB Collection
# ==========================================

def create_collection(embedding_function):

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        embedding_function=embedding_function,

        metadata={
            "description": "Diabetes educational knowledge base"
        }

    )

    print("\nChromaDB collection initialized successfully!")

    print("Collection name:", collection.name)

    return collection


# ==========================================
# 7. Generate IDs, Texts and Metadata
# ==========================================

def prepare_records(all_chunks):

    ids = []

    texts = []

    metadatas = []

    for chunk in all_chunks:

        unique_id = (
            f"{chunk['source']}_{chunk['chunk_id']}"
        )

        ids.append(unique_id)

        texts.append(chunk["text"])

        metadatas.append({

            "source": chunk["source"],

            "chunk_id": chunk["chunk_id"]

        })

    return ids, texts, metadatas


# ==========================================
# 8. Store Embeddings in ChromaDB
# ==========================================

def store_embeddings(collection, all_chunks):

    ids, texts, metadatas = prepare_records(
        all_chunks
    )

    if not ids:
        raise ValueError(
            "No document chunks found."
        )

    collection.upsert(

        ids=ids,

        documents=texts,

        metadatas=metadatas

    )

    print("\nDocuments and embeddings stored successfully!")

    print("Total stored chunks:", collection.count())

    return collection


# ==========================================
# 9. Verify Vector Database
# ==========================================

def verify_database(collection):

    print("\n========== DATABASE VERIFICATION ==========")

    print("Collection name:", collection.name)

    print("Total stored chunks:", collection.count())

    stored_data = collection.peek(limit=3)

    print("\nStored sample documents:")

    for document in stored_data["documents"]:

        print("\n", document[:200])


# ==========================================
# 10. Main Execution
# ==========================================

def main():

    print("Building Diabetes Knowledge Vector Database...")

    documents = load_documents()

    all_chunks = create_chunks(documents)

    embedding_function = initialize_embedding_function()

    collection = create_collection(
        embedding_function
    )

    store_embeddings(
        collection,
        all_chunks
    )

    verify_database(collection)

    print("\nVector database build completed successfully!")


if __name__ == "__main__":
    main()
