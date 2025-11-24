# Customer Chat Classification Studio

This project takes a CSV of customer support chats and automatically:
- Extracts each conversation
- Generates a short **primary classification** (what the customer’s issue is)
- Groups issues into broader **general categories**
- Returns an classified CSV data you can download

## Installation
```bash
pip install -r requirements.txt
```

## Environment Setup
Create a `.env` file:
```
OPENAI_API_KEY=sk-proj.....................
```

## Run App
```bash
python gradio_ui.py
```

## CSV Requirements
- Clean data (no missing IDs or chat history)
- Consistent column names
- UTF-8 CSV recommended

## Usage
1. Upload CSV
2. Enter Unique ID column name
3. Enter Chat History column name
4. Run classification
5. Download classified CSV file

## Output Columns
- primary_classification
- general_classification
