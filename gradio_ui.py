# gradio_ui.py

import os
from typing import Optional

import gradio as gr
from dotenv import load_dotenv

from manager import CSVClassificationManager

# Load environment variables (OPENAI_API_KEY etc.)
load_dotenv(override=True)

manager = CSVClassificationManager()


async def run_pipeline(
    csv_file,
    unique_id_column: str,
    chat_history_column: str,
) -> tuple[str, Optional[str]]:
    """
    Async Gradio handler (NOT a generator).

    - Consumes the async generator from CSVClassificationManager.run()
    - Accumulates status lines
    - Returns: (status_log, final_csv_path)
    """
    if csv_file is None:
        return "❗ Please upload a CSV file to begin.", None

    if not unique_id_column.strip() or not chat_history_column.strip():
        return "❗ Please provide both the unique ID and chat history column names.", None

    original_csv_path = csv_file.name
    base_dir, base_name = os.path.split(original_csv_path)
    name_root, _ = os.path.splitext(base_name)

    extracted_csv_path = os.path.join(base_dir, f"{name_root}_extracted.csv")
    classification_csv_path = os.path.join(base_dir, f"{name_root}_classified_temp.csv")
    final_csv_path = os.path.join(base_dir, f"{name_root}_final_classified.csv")

    status_lines: list[str] = []

    try:
        # Consume the manager's async generator fully
        async for message in manager.run(
            original_csv_path=original_csv_path,
            unique_id_column=unique_id_column.strip(),
            chat_history_column=chat_history_column.strip(),
            extracted_csv_path=extracted_csv_path,
            classification_csv_path=classification_csv_path,
            final_csv_path=final_csv_path,
        ):
            status_lines.append(str(message))
    except Exception as exc:
        status_lines.append(f"❌ Pipeline failed: {exc}")
        return "\n".join(status_lines), None

    # When we're here, the final CSV is ready at final_csv_path
    return "\n".join(status_lines), final_csv_path


# -------------------- Gradio UI -------------------- #

with gr.Blocks(theme=gr.themes.Default(primary_hue="sky")) as ui:
    gr.Markdown(
        """
        <div style="text-align:center; padding: 20px 0 10px 0;">
            <h1 style="font-size:2.1rem; margin-bottom:0.3rem;">
                💬 Customer Chat Classification Studio
            </h1>
            <p style="font-size:0.95rem; color:#555;">
                Upload your customer support chats, detect exact issues, and group them into clean categories.
            </p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=5):
            gr.Markdown(
                """
                ### 1️⃣ Upload & Configure

                - Upload a CSV containing customer chat history  
                - Specify the **Unique ID** column  
                - Specify the **Chat History** column
                """
            )

            csv_file = gr.File(
                label="Customer Chats CSV",
                file_types=[".csv"],
                file_count="single",
            )

            unique_id_column = gr.Textbox(
                label="Unique ID Column Name",
                placeholder="e.g. ticket_id, conversation_id, customer_id",
            )

            chat_history_column = gr.Textbox(
                label="Chat History Column Name",
                placeholder="e.g. chat_history, transcript, message_log",
            )

            run_button = gr.Button(" Run Classification", variant="primary")

        with gr.Column(scale=5):
            gr.Markdown(
                """
                ### 2️⃣ Status & Result

                - See the full pipeline log  
                - Get a trace link for debugging  
                - Download the enriched CSV when it’s ready
                """
            )

            status_box = gr.Markdown(
                value="Waiting to start...",
                label="Status Log",
            )

            download_file = gr.File(
                label="Final Classified CSV",
                interactive=False,
            )

    # IMPORTANT: queue=False to avoid Gradio's queue bugs with async
    run_button.click(
        fn=run_pipeline,
        inputs=[csv_file, unique_id_column, chat_history_column],
        outputs=[status_box, download_file],
        queue=False,
    )

if __name__ == "__main__":
    ui.launch(inbrowser=True)
