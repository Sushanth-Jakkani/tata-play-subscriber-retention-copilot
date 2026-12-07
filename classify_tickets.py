
import pandas as pd
import mock_llm
import llm_client

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------
# 1. LOAD AND FILTER TICKETS
# --------------------------------------------------

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

# Remove the four unreadable tickets containing "..."
tickets = tickets[
    ~tickets["text"].str.contains(r"\.\.\.", na=False)
].copy()

print("Readable tickets:", len(tickets))


# --------------------------------------------------
# 2. CONVERT LANGCHAIN MESSAGES FOR OUR LLM CLIENT
# --------------------------------------------------

def call_prompt(prompt_value):
    """Convert LangChain messages into the format expected by call_llm."""
    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return llm_client.call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )


# --------------------------------------------------
# 3. DEFINE THE THREE CLASSIFICATION PROMPTS
# --------------------------------------------------

weak_system = "TICKET CLASSIFIER. Classify the ticket."

strong_system = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.

Classify the customer's ticket into exactly one of these four categories:
- billing
- signal
- plan_change
- cancellation

Understand the main issue described by the customer.
Do not create new categories.
Respond with only the label. Do not provide explanations.
"""

# Build the few-shot examples in the exact format
# expected by mock_llm.py.
example_text = "\n\n".join(
    f"Ticket: {row['text']}\nLabel: {row['label']}"
    for _, row in examples.iterrows()
)

few_shot_system = strong_system + "\n\nHere are classification examples:\n\n" + example_text


# --------------------------------------------------
# 4. CREATE LANGCHAIN CHAINS
# --------------------------------------------------

def create_chain(system_prompt):
    """Create a ticket classification chain using LangChain."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | call_prompt | StrOutputParser()


weak_chain = create_chain(weak_system)
zero_shot_chain = create_chain(strong_system)
few_shot_chain = create_chain(few_shot_system)


# --------------------------------------------------
# 5. RUN CLASSIFICATION
# --------------------------------------------------

def run_classification(chain, run_name):
    """Classify all readable tickets and report recovered rate limits."""
    mock_llm.reset()
    llm_client.RECOVERED_RATE_LIMITS = 0

    predictions = []

    print(f"\nRunning: {run_name}")

    for _, row in tickets.iterrows():
        prediction = chain.invoke({"ticket": row["text"]})
        predictions.append(prediction.strip().lower())

    recovered = llm_client.RECOVERED_RATE_LIMITS

    valid_labels = {
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    }

    valid_count = sum(
        prediction in valid_labels
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
    )

    accuracy = correct_count / len(tickets)

    print("Valid labels:", valid_count, "/", len(tickets))
    print("Correct predictions:", correct_count)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Recovered rate limits:", recovered)

    return predictions


# --------------------------------------------------
# 6. EXECUTE ALL THREE EXPERIMENTS
# --------------------------------------------------

weak_predictions = run_classification(
    weak_chain,
    "Weak Prompt"
)

zero_shot_predictions = run_classification(
    zero_shot_chain,
    "Strong Zero-Shot Prompt"
)

few_shot_predictions = run_classification(
    few_shot_chain,
    "Few-Shot Prompt"
)


# --------------------------------------------------
# 7. SAVE REQUIRED OUTPUT
# --------------------------------------------------

results = pd.DataFrame({
    "ticket_id": tickets["ticket_id"],
    "true_category": tickets["true_category"],
    "zero_shot": zero_shot_predictions,
    "few_shot": few_shot_predictions
})

results.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print("\nSaved: outputs/ticket_classification.csv")


# --------------------------------------------------
# 8. DISPLAY FEW-SHOT MISCLASSIFICATIONS
# --------------------------------------------------

wrong = results[
    results["few_shot"] != results["true_category"]
]

print("\nFEW-SHOT MISCLASSIFICATIONS")
print(wrong.to_string(index=False))

print("\nTotal few-shot errors:", len(wrong))
print("\nCLASSIFICATION EXPERIMENT COMPLETE!")
