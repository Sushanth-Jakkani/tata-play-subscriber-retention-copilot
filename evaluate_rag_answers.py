
from pathlib import Path
import pandas as pd

from rag_system import build_vector_database, retrieve
from rag_answer import answer, FALLBACK_MESSAGE
from llm_client import call_llm


def evaluate_answers():
    """Compare grounded and ungrounded answers on all policy evaluation questions."""

    eval_df = pd.read_csv("data/raw/policy_eval.csv")

    client, collection = build_vector_database()

    results = []

    for index, row in eval_df.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        answerable = pd.notna(expected_file)

        # ---------------------------------
        # 1. GROUNDED RAG
        # ---------------------------------

        grounded_answer, grounded_sources = answer(
            question, collection
        )

        if answerable:
            grounded_correct = (
                str(expected_fact).lower()
                in grounded_answer.lower()
            )
        else:
            grounded_correct = (
                grounded_answer == FALLBACK_MESSAGE
            )

        # ---------------------------------
        # 2. UNGROUNDED RAG
        # ---------------------------------

        retrieved = retrieve(question, collection, k=3)

        context_parts = []

        for item in retrieved:
            context_parts.append(
                f'[{item["source"]}]\n{item["text"]}'
            )

        context = "\n\n".join(context_parts)

        ungrounded_messages = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ]

        ungrounded_answer = call_llm(
            ungrounded_messages,
            temperature=0.0,
            max_tokens=300
        )

        if answerable:
            ungrounded_correct = (
                str(expected_fact).lower()
                in ungrounded_answer.lower()
            )
        else:
            ungrounded_correct = (
                ungrounded_answer == FALLBACK_MESSAGE
            )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "grounded_answer": grounded_answer,
            "grounded_sources": ", ".join(grounded_sources),
            "grounded_correct": grounded_correct,
            "ungrounded_answer": ungrounded_answer,
            "ungrounded_correct": ungrounded_correct
        })

        print(f"\nQuestion {index + 1}/16: {question}")
        print("Grounded:", grounded_answer)
        print("Ungrounded:", ungrounded_answer)

    # ---------------------------------
    # 3. EVALUATION SUMMARY
    # ---------------------------------

    result_df = pd.DataFrame(results)

    answerable_results = result_df[
        result_df["expected_file"].notna()
    ]

    unanswerable_results = result_df[
        result_df["expected_file"].isna()
    ]

    grounded_answerable = answerable_results[
        "grounded_correct"
    ].sum()

    grounded_fallback = (
        unanswerable_results["grounded_correct"].sum()
    )

    ungrounded_answerable = answerable_results[
        "ungrounded_correct"
    ].sum()

    ungrounded_fallback = (
        unanswerable_results["ungrounded_correct"].sum()
    )

    print("\n" + "=" * 60)
    print("GROUNDED VS UNGROUNDED RAG EVALUATION")
    print("=" * 60)

    print("\nGROUNDED RAG")
    print(
        "Correct answerable facts:",
        grounded_answerable, "/", len(answerable_results)
    )
    print(
        "Correct unanswerable fallbacks:",
        grounded_fallback, "/", len(unanswerable_results)
    )

    print("\nUNGROUNDED RAG")
    print(
        "Correct answerable facts:",
        ungrounded_answerable, "/", len(answerable_results)
    )
    print(
        "Correct unanswerable fallbacks:",
        ungrounded_fallback, "/", len(unanswerable_results)
    )

    output_path = Path("outputs/rag_eval.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    print("\nSaved:", output_path)
    print("\nRAG ANSWER EVALUATION COMPLETE!")


if __name__ == "__main__":
    evaluate_answers()
