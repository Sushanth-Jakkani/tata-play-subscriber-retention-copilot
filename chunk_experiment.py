
from pathlib import Path
import pandas as pd
import chromadb

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)

from rag_system import POLICY_DIR, MODEL_NAME, chunk_text
from llm_client import call_llm

THRESHOLD = 0.32


def build_experiment_collection(chunk_size, overlap, collection_name):
    """Build an in-memory Chroma collection for a chosen chunk configuration."""

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME
    )

    client = chromadb.Client()

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for index, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "source": file_path.name,
                "chunk_index": index
            })
            ids.append(f"{file_path.stem}_{index}")

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(
        f"\nChunk size={chunk_size}, overlap={overlap}, "
        f"total chunks={collection.count()}"
    )

    return client, collection


def evaluate_configuration(chunk_size, overlap, collection_name, eval_df):
    """Evaluate retrieval and grounded answer accuracy for one chunk configuration."""

    client, collection = build_experiment_collection(
        chunk_size,
        overlap,
        collection_name
    )

    retrieval_correct = 0
    answer_correct = 0
    answerable_count = 0

    for _, row in eval_df.iterrows():

        expected_file = row["expected_file"]

        if pd.isna(expected_file):
            continue

        answerable_count += 1

        question = row["question"]
        expected_fact = str(row["expected_fact"])

        retrieved = collection.query(
            query_texts=[question],
            n_results=3
        )

        documents = retrieved["documents"][0]
        metadatas = retrieved["metadatas"][0]
        distances = retrieved["distances"][0]

        results = []

        for document, metadata, distance in zip(
            documents, metadatas, distances
        ):
            results.append({
                "source": metadata["source"],
                "text": document,
                "similarity": 1 - distance
            })

        # Check whether expected policy appears in top 3
        top3_sources = [item["source"] for item in results]

        if expected_file in top3_sources:
            retrieval_correct += 1

        # Apply similarity threshold
        if results[0]["similarity"] < THRESHOLD:
            generated_answer = (
                "I don't have enough information to answer that."
            )
        else:
            context = "\n\n".join(
                f'[{item["source"]}]\n{item["text"]}'
                for item in results
            )

            messages = [
                {
                    "role": "system",
                    "content": (
                        "POLICY ASSISTANT. Answer the question using "
                        "only the provided policy context. Do not invent "
                        "or assume information. If the context does not "
                        "contain the answer, clearly state that there is "
                        "insufficient information."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"CONTEXT:\n{context}\n\n"
                        f"QUESTION:\n{question}"
                    )
                }
            ]

            generated_answer = call_llm(
                messages,
                temperature=0.0,
                max_tokens=300
            )

        if expected_fact.lower() in generated_answer.lower():
            answer_correct += 1

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "retrieval_top3_correct": retrieval_correct,
        "grounded_answers_correct": answer_correct,
        "answerable_questions": answerable_count
    }


def main():
    """Compare 400/60 and 200/30 RAG chunk configurations."""

    eval_df = pd.read_csv("data/raw/policy_eval.csv")

    configurations = [
        (400, 60, "policy_400_60"),
        (200, 30, "policy_200_30")
    ]

    results = []

    for chunk_size, overlap, collection_name in configurations:

        result = evaluate_configuration(
            chunk_size,
            overlap,
            collection_name,
            eval_df
        )

        results.append(result)

    result_df = pd.DataFrame(results)

    output_path = Path("outputs/chunk_experiment_results.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("CHUNK SIZE EXPERIMENT RESULTS")
    print("=" * 60)

    print(result_df.to_string(index=False))

    print("\nSaved:", output_path)
    print("\nCHUNK EXPERIMENT COMPLETE!")


if __name__ == "__main__":
    main()
