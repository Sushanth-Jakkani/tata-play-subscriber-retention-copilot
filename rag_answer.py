
from rag_system import build_vector_database, retrieve
from llm_client import call_llm

# Similarity threshold based on our retrieval evaluation
SIMILARITY_THRESHOLD = 0.32

FALLBACK_MESSAGE = "I don't have enough information to answer that."


def answer(question, collection):
    """Generate an answer using retrieved policy context and a similarity threshold."""

    # Retrieve the top 3 relevant policy chunks
    results = retrieve(question, collection, k=3)

    if not results:
        return FALLBACK_MESSAGE, []

    # Check the best similarity score
    best_similarity = results[0]["similarity"]

    print(f"\nBest similarity: {best_similarity:.4f}")

    # Reject questions that are not sufficiently supported by policy documents
    if best_similarity < SIMILARITY_THRESHOLD:
        return FALLBACK_MESSAGE, []

    # Build policy context from retrieved chunks
    context_parts = []

    for item in results:
        context_parts.append(
            f'[{item["source"]}]\n{item["text"]}'
        )

    context = "\n\n".join(context_parts)

    # System instruction: answer only from retrieved policy context
    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer the question using only the "
                "provided policy context. Do not invent or assume information. "
                "If the context does not contain the answer, clearly state "
                "that there is insufficient information."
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

    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    sources = list(dict.fromkeys(
        item["source"] for item in results
    ))

    return response, sources


if __name__ == "__main__":

    # Initialize the policy vector database
    client, collection = build_vector_database()

    test_questions = [
        "My top-up money was deducted but the recharge failed. When will I get it back?",
        "I want to downgrade to a cheaper pack. When will it take effect?",
        "I am a long-term subscriber and may leave. What discount can I get?",
        "Give me a recipe for paneer butter masala.",
        "Is international roaming available on the mobile app?"
    ]

    print("\n" + "=" * 60)
    print("GROUNDED RAG ANSWER TEST")
    print("=" * 60)

    for question in test_questions:

        print("\nQUESTION:")
        print(question)

        response, sources = answer(question, collection)

        print("\nANSWER:")
        print(response)

        print("\nSOURCES:")
        print(sources)

        print("-" * 60)
