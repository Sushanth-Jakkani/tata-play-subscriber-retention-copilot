
import json
import re
import pandas as pd

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
import llm_client


# --------------------------------------------------
# 1. DEFINE PYDANTIC SCHEMA
# --------------------------------------------------

class TicketRecord(BaseModel):
    """Validate the structured information extracted from a support ticket."""

    subscriber_id: Optional[str]
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# --------------------------------------------------
# 2. DEMONSTRATE PYDANTIC VALIDATION
# --------------------------------------------------

print("\nPYDANTIC VALIDATION DEMONSTRATION")

valid_example = TicketRecord(
    subscriber_id="TP00123",
    category="billing",
    urgency="3",
    wants_refund=True
)

print("Valid record:", valid_example)
print("Urgency value:", valid_example.urgency)
print("Urgency type:", type(valid_example.urgency))

try:
    TicketRecord(
        subscriber_id="TP00123",
        category="billing",
        urgency=9,
        wants_refund=True
    )
except ValidationError as error:
    print("\nInvalid urgency rejected:")
    print(error)

try:
    TicketRecord(
        subscriber_id="TP00123",
        category="refund",
        urgency=3,
        wants_refund=True
    )
except ValidationError as error:
    print("\nInvalid category rejected:")
    print(error)


# --------------------------------------------------
# 3. CREATE OUTPUT PARSER
# --------------------------------------------------

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

format_instructions = parser.get_format_instructions()


# --------------------------------------------------
# 4. CREATE EXTRACTION PROMPT
# --------------------------------------------------

system_prompt = """
TICKET EXTRACTOR

Extract structured information from the customer support ticket.

Rules:
1. Extract subscriber_id if present. Otherwise use null.
2. Choose exactly one category:
   billing, signal, plan_change, cancellation, other.
3. Set urgency to an integer from 1 to 5.
4. Set wants_refund to true only when the customer explicitly
   requests a refund. Otherwise set it to false.
5. Do not invent missing information.
6. Return only valid JSON following the required schema.

{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{ticket}")
])

prompt = prompt.partial(
    format_instructions=format_instructions
)


# --------------------------------------------------
# 5. CONVERT PROMPT MESSAGES AND CALL LLM
# --------------------------------------------------

def call_extraction_llm(prompt_value):
    """Convert LangChain messages and call the configured LLM client."""

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []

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


chain = prompt | call_extraction_llm


# --------------------------------------------------
# 6. LOAD ALL 150 TICKETS
# --------------------------------------------------

tickets = pd.read_csv("data/raw/tickets.csv")

print("\nTotal tickets:", len(tickets))


# --------------------------------------------------
# 7. EXTRACT, VALIDATE AND RETRY
# --------------------------------------------------

def extract_ticket(ticket_text):
    """Extract a ticket record, retry validation failures twice, then flag review."""

    messages = prompt.invoke({"ticket": ticket_text}).to_messages()

    validation_attempts = 0
    first_error = None

    for attempt in range(3):

        if attempt == 0:
            response = chain.invoke({"ticket": ticket_text})
        else:
            # Include the previous invalid response and validation error.
            response = llm_client.call_llm(
                [
                    {
                        "role": "system",
                        "content": system_prompt.replace(
                            "{format_instructions}",
                            format_instructions
                        )
                    },
                    {
                        "role": "user",
                        "content": ticket_text
                    },
                    {
                        "role": "assistant",
                        "content": previous_response
                    },
                    {
                        "role": "user",
                        "content": (
                            "VALIDATION ERROR: "
                            + str(previous_error)
                            + "\nPlease correct the JSON and return only valid JSON."
                        )
                    }
                ],
                temperature=0.0,
                max_tokens=300
            )

        try:
            record = parser.parse(response)

            result = record.model_dump()
            result["status"] = (
                "success" if attempt == 0 else "recovered"
            )
            return result

        except (ValidationError, ValueError, json.JSONDecodeError) as error:

            validation_attempts += 1

            if first_error is None:
                first_error = str(error)

            previous_response = response
            previous_error = error

    return {
        "subscriber_id": None,
        "category": None,
        "urgency": None,
        "wants_refund": None,
        "status": "manual_review",
        "error": first_error
    }


# --------------------------------------------------
# 8. PROCESS ALL TICKETS
# --------------------------------------------------

mock_llm.reset()
llm_client.RECOVERED_RATE_LIMITS = 0

results = []

for index, row in tickets.iterrows():

    extracted = extract_ticket(row["text"])

    extracted["ticket_id"] = row["ticket_id"]
    results.append(extracted)

    if (index + 1) % 25 == 0:
        print(f"Processed {index + 1}/{len(tickets)} tickets")


# --------------------------------------------------
# 9. SAVE JSONL OUTPUT
# --------------------------------------------------

output_path = "outputs/ticket_extraction.jsonl"

with open(output_path, "w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result) + "\n")


# --------------------------------------------------
# 10. REPORT RESULTS
# --------------------------------------------------

result_df = pd.DataFrame(results)

print("\nEXTRACTION RESULTS")
print("Total tickets:", len(result_df))

print("\nStatus counts:")
print(result_df["status"].value_counts())

print(
    "\nRecovered rate limits:",
    llm_client.RECOVERED_RATE_LIMITS
)

valid_records = result_df[
    result_df["status"].isin(["success", "recovered"])
]

print("\nValid extracted records:", len(valid_records))
print(
    "First-attempt successes:",
    (result_df["status"] == "success").sum()
)
print(
    "Recovered after retry:",
    (result_df["status"] == "recovered").sum()
)
print(
    "Manual review:",
    (result_df["status"] == "manual_review").sum()
)

if len(valid_records) > 0:
    print(
        "\nWants refund:",
        valid_records["wants_refund"].sum()
    )

    print(
        "Missing subscriber IDs:",
        valid_records["subscriber_id"].isna().sum()
    )

print("\nSaved:", output_path)
print("TICKET EXTRACTION COMPLETE!")
