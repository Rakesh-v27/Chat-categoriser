import os
import json
from typing import List, Any

import pandas as pd
from pydantic import BaseModel
from agents import Agent, function_tool



class ChatRecord(BaseModel):
    unique_id: str
    chat_history: str


class ExtractChatDataInput(BaseModel):
    csv_path: str
    unique_id_column: str
    chat_history_column: str
    output_csv_path: str = "extracted_chat_data.csv"


class ExtractChatDataOutput(BaseModel):
    status: str
    output_csv_path: str
    row_count: int
    records: List[ChatRecord]


class MergeClassificationInput(BaseModel):
    original_csv_path: str
    classification_csv_path: str
    unique_id_column: str
    primary_class_column: str = "primary_classification"
    general_class_column: str = "general_classification"
    output_csv_path: str = "classified_output.csv"


class MergeClassificationOutput(BaseModel):
    status: str
    output_csv_path: str
    row_count: int



@function_tool
def extract_chat_data(
    args: ExtractChatDataInput,
) -> ExtractChatDataOutput:
    """Read a CSV and extract the unique ID + chat history columns."""
    if not os.path.exists(args.csv_path):
        raise FileNotFoundError(f"CSV file not found at: {args.csv_path}")

    df = pd.read_csv(args.csv_path)

    missing = [c for c in [args.unique_id_column, args.chat_history_column] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    trimmed = df[[args.unique_id_column, args.chat_history_column]].copy()
    trimmed.to_csv(args.output_csv_path, index=False)

    records: list[ChatRecord] = []
    for _, row in trimmed.iterrows():
        records.append(
            ChatRecord(
                unique_id=row[args.unique_id_column],
                chat_history=row[args.chat_history_column],
            )
        )

    output = ExtractChatDataOutput(
        status="success",
        output_csv_path=args.output_csv_path,
        row_count=len(trimmed),
        records=records,
    )
    data = output.model_dump()
    data["records"] = [record.model_dump() for record in records]
    return json.dumps(data, ensure_ascii=False)


@function_tool
def merge_classification_results(
    args: MergeClassificationInput,
) -> MergeClassificationOutput:
    """Merge classifier output back into the original CSV."""
    if not os.path.exists(args.original_csv_path):
        raise FileNotFoundError(f"Original CSV not found at: {args.original_csv_path}")
    if not os.path.exists(args.classification_csv_path):
        raise FileNotFoundError(f"Classification CSV not found at: {args.classification_csv_path}")

    df_original = pd.read_csv(args.original_csv_path)
    df_class = pd.read_csv(args.classification_csv_path)

    required_cols = [
        args.unique_id_column,
        args.primary_class_column,
        args.general_class_column,
    ]
    missing = [c for c in required_cols if c not in df_class.columns]
    if missing:
        raise ValueError(f"Missing columns in classification CSV: {missing}")

    df_merge = df_original.merge(
        df_class[[args.unique_id_column, args.primary_class_column, args.general_class_column]],
        on=args.unique_id_column,
        how="left",
        suffixes=("", "_classified"),
    )

    df_merge.to_csv(args.output_csv_path, index=False)

    output = MergeClassificationOutput(
        status="success",
        output_csv_path=args.output_csv_path,
        row_count=len(df_merge),
    )
    return json.dumps(output.model_dump(), ensure_ascii=False)



INSTRUCTIONS = """
You are a CSV handler agent for a customer-service analytics pipeline.

- Use `extract_chat_data` when given an uploaded CSV path plus the names of the
  unique ID and chat history columns. Extract those columns, save them as a new
  CSV, and return a list of ChatRecord objects for a classifier agent.
- After classification, use `merge_classification_results` to merge the
  primary and general classification columns back into the original CSV and
  save a final CSV for download.

Important:
- After running the requested tool, immediately return exactly the tool's structured
  response with no extra narration or formatting.
- Do not summarize, add explanations, or transform the tool output.

Always validate required columns and preserve all original columns.
Return the final output path so the UI can expose it as a download.
"""

csv_handler_agent = Agent(
    name="CSV handler agent",
    instructions=INSTRUCTIONS,
    tools=[extract_chat_data, merge_classification_results],
    model="gpt-4o-mini",
    tool_use_behavior="stop_on_first_tool",
)
