
from pathlib import Path
import re

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import mock_llm


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

POLICY_DIR = Path("data/policies")
CHUNK_SIZE = 400
OVERLAP = 60
TOP_K = 3

MODEL_NAME = "all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. SPLIT POLICY TEXT INTO CHUNKS
# --------------------------------------------------

def chunk_text(text, chunk_size=400, overlap=60):
    """Split text into overlapping character-based chunks."""

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

        if start + chunk_size >= len(text):
            break

    return chunks


# --------------------------------------------------
# 3. LOAD POLICY DOCUMENTS
# --------------------------------------------------

def load_policy_documents():
    """Load all policy text files and create metadata for each chunk."""

    documents = []
    metadatas = []
    ids = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):

        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text, CHUNK_SIZE, OVERLAP)

        print(f"{file_path.name}: {len(chunks)} chunks")

        for index, chunk in enumerate(chunks):

            documents.append(chunk)

            metadatas.append({
                "source": file_path.name,
                "chunk_index": index
            })

            ids.append(f"{file_path.stem}_{index}")

    return documents, metadatas, ids


# --------------------------------------------------
# 4. CREATE IN-MEMORY CHROMA DATABASE
# --------------------------------------------------

def build_vector_database():
    """Create a Chroma collection using cosine similarity."""

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME
    )

    client = chromadb.Client()

    collection = client.create_collection(
        name="tata_play_policies",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents, metadatas, ids = load_policy_documents()

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print("\nTotal policy chunks:", collection.count())

    return client, collection


# --------------------------------------------------
# 5. SEMANTIC RETRIEVAL
# --------------------------------------------------

def retrieve(question, collection, k=TOP_K):
    """Retrieve the most relevant policy chunks for a question."""

    results = collection.query(
        query_texts=[question],
        n_results=k
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        retrieved.append({
            "source": metadata["source"],
            "chunk_index": metadata["chunk_index"],
            "similarity": 1 - distance,
            "text": document
        })

    return retrieved


# --------------------------------------------------
# 6. KEYWORD SEARCH BASELINE
# --------------------------------------------------

def keyword_search(question, documents, metadatas):
    """Rank policy chunks using shared non-stopword terms."""

    stop_words = set(mock_llm.STOP)

    question_words = set(
        re.findall(r"[a-z]+", question.lower())
    ) - stop_words

    ranked = []

    for document, metadata in zip(documents, metadatas):

        document_words = set(
            re.findall(r"[a-z]+", document.lower())
        ) - stop_words

        score = len(question_words & document_words)

        ranked.append({
            "source": metadata["source"],
            "score": score,
            "text": document
        })

    # Alphabetical source order resolves equal-score ties.
    ranked.sort(
        key=lambda item: (
            -item["score"],
            item["source"]
        )
    )

    return ranked


# --------------------------------------------------
# 7. RUN INITIAL RETRIEVAL CHECK
# --------------------------------------------------

if __name__ == "__main__":

    client, collection = build_vector_database()

    test_question = (
        "My top-up money was deducted but the recharge "
        "did not go through. When will I get it back?"
    )

    print("\nTEST QUESTION:")
    print(test_question)

    results = retrieve(test_question, collection)

    print("\nTOP 3 SEMANTIC RESULTS")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print("Source:", result["source"])
        print("Similarity:", round(result["similarity"], 4))
        print("Text:", result["text"])

    print("\nRAG SYSTEM INITIALIZATION COMPLETE!")
