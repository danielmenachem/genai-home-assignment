import json
import logging
import os

from pathlib import Path
from dotenv import load_dotenv
from openai import AzureOpenAI

from .ocr import analyze_document, selected_labels
from .extract import extract_form
from .logging_setup import setup_logging

if __name__ == "__main__":
    setup_logging()
    logger = logging.getLogger(__name__)
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")

    with AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_KEY"],
        api_version="2024-10-21",
    ) as client:
        for file_name in ("283_ex2.pdf", "283_ex3.pdf"):
            form_path = project_root / "phase1_data" / file_name
            ocr_result = analyze_document(form_path)
            logger.debug("OCR content:\n%s", ocr_result.content)
            labels = selected_labels(ocr_result)

            extracted = extract_form(
                ocr_result,
                client,
                os.environ["AZURE_OPENAI_GPT4O_MINI_DEPLOYMENT"],
            )

            print(f"\n --- {file_name} ---")
            print("Selected labels:", labels)
            print(extracted.model_dump_json(indent=2))

