import os
import json
import ast
from typing import AsyncGenerator, Type, TypeVar

import pandas as pd
from pydantic import BaseModel, ValidationError

from agents import Runner, trace, gen_trace_id

from CSV_handler_agent import (
    csv_handler_agent,
    ExtractChatDataOutput,
    MergeClassificationOutput,
)

from Classifier_agent import (
    classifier_agent,
    ClassificationInput,
    ClassificationOutput,
)

TOutput = TypeVar("TOutput", bound=BaseModel)


class CSVClassificationManager:

    async def run(
        self,
        original_csv_path: str,
        unique_id_column: str,
        chat_history_column: str,
        extracted_csv_path: str = "extracted_chat_data.csv",
        classification_csv_path: str = "classification_results.csv",
        final_csv_path: str = "final_classified_output.csv",
    ) -> AsyncGenerator[str, None]:
        """
        Orchestrate the full pipeline:
        1) Extract chat data from CSV
        2) Classify each chat (primary + general)
        3) Merge results back into original CSV

        Yields status updates and finally the path to the final CSV.
        """
        trace_id = gen_trace_id()
        with trace("CSV classification trace", trace_id=trace_id):
            trace_url = f"https://platform.openai.com/traces/trace?trace_id={trace_id}"
            print(f"View trace: {trace_url}")
            yield f"View trace: {trace_url}"

            # 1) Extract chat data
            print("Step 1/3: Extracting chat data from CSV...")
            yield "Step 1/3: Extracting chat data from CSV..."
            extract_output = await self.extract_chat_data(
                original_csv_path=original_csv_path,
                unique_id_column=unique_id_column,
                chat_history_column=chat_history_column,
                extracted_csv_path=extracted_csv_path,
            )
            
            row_count = getattr(
                extract_output,
                "row_count",
                len(getattr(extract_output, "records", []) or []),
            )
            print(f"Extracted {row_count} chat records.")
            yield f"Extracted {row_count} chat records."

            # 2) Classify chats
            print("Step 2/3: Running classifier agent on extracted chats...")
            yield "Step 2/3: Running classifier agent on extracted chats..."
            classification_output = await self.classify_records(extract_output)
            print("Classification complete, saving classification CSV...")
            yield "Classification complete, saving classification CSV..."

            
            self.save_classification_csv(
                classification_output,
                classification_csv_path,
                unique_id_column,
            )

            print("Step 3/3: Merging classification results into original CSV...")
            yield "Step 3/3: Merging classification results into original CSV..."
            merge_output = await self.merge_results(
                original_csv_path=original_csv_path,
                unique_id_column=unique_id_column,
                classification_csv_path=classification_csv_path,
                final_csv_path=final_csv_path,
            )

            print(f"Pipeline complete. Final CSV: {merge_output.output_csv_path}")
            yield f"Pipeline complete. Final CSV ready: {merge_output.output_csv_path}"

            yield merge_output.output_csv_path

    async def extract_chat_data(
        self,
        original_csv_path: str,
        unique_id_column: str,
        chat_history_column: str,
        extracted_csv_path: str,
    ) -> ExtractChatDataOutput:
        """
        Ask the csv_handler_agent to use extract_chat_data and return structured output.
        """
        agent_input = (
            "You are the CSV handler.\n"
            "Use the `extract_chat_data` tool with the following arguments:\n"
            f"- csv_path: {original_csv_path}\n"
            f"- unique_id_column: {unique_id_column}\n"
            f"- chat_history_column: {chat_history_column}\n"
            f"- output_csv_path: {extracted_csv_path}\n"
            "Return the tool's structured output."
        )

        result = await Runner.run(
            csv_handler_agent,
            agent_input,
        )

        return self._parse_agent_output(result, ExtractChatDataOutput)

    async def classify_records(
        self,
        extract_output: ExtractChatDataOutput,
    ) -> ClassificationOutput:
        """
        Call the classifier_agent with the extracted records to produce
        primary + general classifications.
        """

        records_payload = []
        for record in extract_output.records:
            if isinstance(record, BaseModel):
                records_payload.append(record.model_dump())
            else:
                records_payload.append(record)

        classification_input = ClassificationInput(records=records_payload)

        payload = json.dumps(classification_input.model_dump(), ensure_ascii=False)

        result = await Runner.run(
            classifier_agent,
            payload,
        )

        return self._parse_agent_output(result, ClassificationOutput)


    def save_classification_csv(
        self,
        classification_output: ClassificationOutput,
        classification_csv_path: str,
        unique_id_column: str,
    ) -> None:
        """
        Save the classifier output (4 columns) into a CSV file.
        Columns: unique_id, chat_history, primary_classification, general_classification
        """
        records = [record.model_dump() for record in classification_output.records]

        if not records:
            df = pd.DataFrame(
                columns=[
                    "unique_id",
                    "chat_history",
                    "primary_classification",
                    "general_classification",
                ]
            )
        else:
            df = pd.DataFrame(records)

        if unique_id_column != "unique_id" and "unique_id" in df.columns:
            df = df.rename(columns={"unique_id": unique_id_column})

        df.to_csv(classification_csv_path, index=False)


    async def merge_results(
        self,
        original_csv_path: str,
        unique_id_column: str,
        classification_csv_path: str,
        final_csv_path: str,
    ) -> MergeClassificationOutput:
        """
        Ask the csv_handler_agent to merge the classification CSV back into the
        original CSV, producing a final downloadable file.
        """
        agent_input = (
            "You are the CSV handler.\n"
            "Use the `merge_classification_results` tool with the following arguments:\n"
            f"- original_csv_path: {original_csv_path}\n"
            f"- classification_csv_path: {classification_csv_path}\n"
            f"- unique_id_column: {unique_id_column}\n"
            "- primary_class_column: primary_classification\n"
            "- general_class_column: general_classification\n"
            f"- output_csv_path: {final_csv_path}\n"
            "Return the tool's structured output."
        )

        result = await Runner.run(
            csv_handler_agent,
            agent_input,
        )

        return self._parse_agent_output(result, MergeClassificationOutput)


    def _parse_agent_output(self, result, model_cls: Type[TOutput]) -> TOutput:
        """Normalise agent output into the requested Pydantic model."""
        final_output = result.final_output

        if isinstance(final_output, model_cls):
            return final_output

        if isinstance(final_output, BaseModel):
            data = final_output.model_dump()
        elif isinstance(final_output, str):
            text = final_output.strip()
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                sanitized = self._sanitize_pydantic_repr(text, model_cls)
                try:
                    data = ast.literal_eval(sanitized)
                except Exception as exc:
                    raise ValueError(
                        f"Agent output is not valid JSON for {model_cls.__name__}: {final_output}"
                    ) from exc
        elif isinstance(final_output, dict):
            data = final_output
        else:
            raise TypeError(
                f"Unsupported agent output type {type(final_output).__name__} for {model_cls.__name__}"
            )

        try:
            return model_cls.model_validate(data)
        except ValidationError as exc:
            raise ValueError(
                f"Agent output cannot be parsed as {model_cls.__name__}: {exc}"
            ) from exc

    def _sanitize_pydantic_repr(self, text: str, model_cls: Type[TOutput]) -> str:
        """
        Convert string representations of Pydantic models (e.g. `ChatRecord(...)`) into
        literal dict expressions so ast.literal_eval can parse them.
        """
        replacements = {
            "ExtractChatDataOutput(": "dict(",
            "MergeClassificationOutput(": "dict(",
            "ClassificationOutput(": "dict(",
            "ClassifiedRecord(": "dict(",
            "ChatRecord(": "dict(",
        }
        replacements[f"{model_cls.__name__}("] = "dict("

        sanitized = text
        for original, replacement in replacements.items():
            sanitized = sanitized.replace(original, replacement)

        return sanitized
