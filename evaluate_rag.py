
from pathlib import Path
import pandas as pd

from rag_system import (
    build_vector_database,
    retrieve,
    load_policy_documents,
    keyword_search
)


def evaluate_rag():
    """Evaluate semantic retrieval and keyword search on policy questions."""

    eval_path = Path("data/raw/policy_eval.csv")
    output_path = Path("outputs/rag_retrieval_eval.csv")

    evaluation_df = pd.read_csv(eval_path)

    # Build the vector database
    client, collection = build_vector_database()

    # Load documents for keyword baseline
    documents, metadatas, ids = load_policy_documents()

    results = []

    for _, row in evaluation_df.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        # Handle unanswered questions
        if pd.isna(expected_file):
            expected_file = None

        # Semantic retrieval
        semantic_results = retrieve(question, collection, k=3)

        top1 = semantic_results[0]
        top3_sources = [item["source"] for item in semantic_results]

        top1_correct = (
            top1["source"] == expected_file
            if expected_file else False
        )

        top3_correct = (
            expected_file in top3_sources
            if expected_file else False
        )

        # Keyword baseline
        keyword_results = keyword_search(
            question, documents, metadatas
        )

        keyword_top1 = keyword_results[0]["source"]

        keyword_correct = (
            keyword_top1 == expected_file
            if expected_file else False
        )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "semantic_top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "semantic_top1_correct": top1_correct,
            "semantic_top3_correct": top3_correct,
            "keyword_top1_source": keyword_top1,
            "keyword_top1_correct": keyword_correct
        })

    result_df = pd.DataFrame(results)

    # Separate answerable questions
    answerable = result_df[result_df["expected_file"].notna()]
    unanswerable = result_df[result_df["expected_file"].isna()]

    print("\n" + "=" * 55)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 55)

    print("\nTOTAL QUESTIONS:", len(result_df))
    print("ANSWERABLE QUESTIONS:", len(answerable))
    print("UNANSWERABLE QUESTIONS:", len(unanswerable))

    print("\nSEMANTIC SEARCH RESULTS")
    print(
        "Top-1 correct:",
        answerable["semantic_top1_correct"].sum(),
        "/",
        len(answerable)
    )
    print(
        "Top-3 correct:",
        answerable["semantic_top3_correct"].sum(),
        "/",
        len(answerable)
    )

    print("\nKEYWORD SEARCH RESULTS")
    print(
        "Top-1 correct:",
        answerable["keyword_top1_correct"].sum(),
        "/",
        len(answerable)
    )

    print("\nANSWERABLE QUESTION SIMILARITY")
    print("Minimum:", round(answerable["top1_similarity"].min(), 4))
    print("Maximum:", round(answerable["top1_similarity"].max(), 4))
    print("Mean:", round(answerable["top1_similarity"].mean(), 4))

    print("\nUNANSWERABLE QUESTION SIMILARITY")
    print(
        unanswerable[
            ["question", "top1_similarity", "semantic_top1_source"]
        ].to_string(index=False)
    )

    nearest_unanswerable = unanswerable.loc[
        unanswerable["top1_similarity"].idxmax()
    ]

    print("\nCLOSEST UNANSWERABLE QUESTION:")
    print(nearest_unanswerable["question"])
    print(
        "Similarity:",
        round(nearest_unanswerable["top1_similarity"], 4)
    )

    # Save evaluation results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    print("\nSaved evaluation:", output_path)
    print("\nRAG RETRIEVAL EVALUATION COMPLETE!")


if __name__ == "__main__":
    evaluate_rag()
