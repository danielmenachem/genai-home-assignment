import os
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import AzureOpenAI

from phase1.extract import extract_form


def test_extract_city_from_ocr_text() -> None:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")

    ocr_text = "רחוב\nמס׳ בית\nיישוב\nהרצל\n10\nאבן יהודה"
    ocr_result = SimpleNamespace(content=ocr_text, tables=None, pages=None)

    with AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_KEY"],
        api_version="2024-10-21",
    ) as client:
        result = extract_form(
            ocr_result,
            client,
            os.environ["AZURE_OPENAI_GPT4O_MINI_DEPLOYMENT"],
        )

    assert result.address.city == "אבן יהודה"
    assert result.lastName == ""