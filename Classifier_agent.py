from typing import Any, List
from pydantic import BaseModel
from agents import Agent



class ChatRecord(BaseModel):
    unique_id: str
    chat_history: str



class ClassifiedRecord(BaseModel):
    unique_id: str
    chat_history: str
    primary_classification: str   
    general_classification: str   


class ClassificationInput(BaseModel):
    records: List[ChatRecord]


class ClassificationOutput(BaseModel):
    records: List[ClassifiedRecord]



INSTRUCTIONS = """
You are a customer support chat classifier.

You will receive a JSON object with a field `records`, which is a list of chat
records. Each record has:
- `unique_id`: an identifier for the row
- `chat_history`: the full customer chat text

Your tasks:

1) PRIMARY CLASSIFICATION (per record)
--------------------------------------
For each record:
- Read the `chat_history`.
- Identify the exact problem or reason why the customer contacted support.
- Write a concise primary classification in 4–6 words.
  Examples:
  - "Flight date change request"
  - "Order cancellation due to delay"
  - "Refund not received yet"
  - "Payment declined by bank"

This text goes into `primary_classification` for that record.

2) GENERAL CLASSIFICATION (across all records)
----------------------------------------------
After you have primary classifications for all records, analyse them as a group.

- Cluster them into a maximum of 5–10 general categories.
- Each category name must be at most 4 words.
- Group similar issues into the same category.
- Only create a new category if the issue is clearly distinct from the others.
  Examples of possible general category names:
  - "Booking Issues"
  - "Refunds and Payments"
  - "Account and Login"
  - "Technical Problems"
  - "Delivery and Shipping"

Assign each record a `general_classification` using one of these categories.

3) OUTPUT FORMAT (VERY IMPORTANT)
---------------------------------
You MUST return JSON that strictly follows this schema:

{
  "records": [
    {
      "unique_id": ...,
      "chat_history": "...",
      "primary_classification": "...",
      "general_classification": "..."
    },
    ...
  ]
}

- Do not include any extra fields.
- Preserve the original `unique_id` and `chat_history` for each record.
- Ensure every record has both `primary_classification` and `general_classification`.

Do NOT output explanations, comments, or markdown. Only output the JSON object.
"""


classifier_agent = Agent(
    name="Classifier agent",
    instructions=INSTRUCTIONS,              
    model="gpt-4o-mini",
    output_type=ClassificationOutput  
)
