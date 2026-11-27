import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from dotenv import load_dotenv
from openai import AzureOpenAI

from phase1.extract import extract_form
from phase1.logging_setup import setup_logging
from phase1.ocr import analyze_document
from phase1.validation import validate_form

setup_logging()
logger = logging.getLogger(__name__)


def extract_uploaded_form(file_bytes: bytes, suffix: str) -> tuple[dict, dict]:
    with TemporaryDirectory() as directory:
        form_path = Path(directory) / f"form{suffix}"
        form_path.write_bytes(file_bytes)
        ocr_result = analyze_document(form_path)

    with AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_KEY"],
        api_version="2024-10-21",
    ) as client:
        result = extract_form(
            ocr_result, client, os.environ["AZURE_OPENAI_GPT4O_MINI_DEPLOYMENT"]
        )
    report = validate_form(result)
    return result.model_dump(mode="json"), report


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    st.title("חילוץ נתונים מטופס 283")

    with st.form("extract_form"):
        uploaded_file = st.file_uploader("העלי טופס PDF או JPG", type=["pdf", "jpg", "jpeg"])
        submitted = st.form_submit_button("חלץ נתונים")

    if not submitted:
        return

    if uploaded_file is None or uploaded_file.size == 0:
        st.warning("יש להעלות קובץ לפני החילוץ.")
        return

    suffix = Path(uploaded_file.name).suffix.lower()
    try:
        with st.spinner("מחלץ נתונים מהטופס…"):
            result, report = extract_uploaded_form(uploaded_file.getvalue(), suffix)
    except KeyError as error:
        logger.error("Missing environment variable: %s", error.args[0])
        st.error(f"חסרה הגדרה בקובץ .env ({error.args[0]}).")
        return
    except Exception:
        logger.exception("Form extraction failed")
        st.error("חילוץ הנתונים נכשל. בדקי שהקובץ תקין ונסי שוב.")
        return

    st.json(result)

    for field in report["missing_fields"]:
        logger.warning("Missing required field: %s", field)
    for issue in report["issues"]:
        logger.warning("Validation issue: %s", issue)

    with st.expander("תוצאות בדיקה"):
        st.metric("שלמות", f"{report['completeness']}%")
        for field in report["missing_fields"]:
            st.warning(f"שדה חובה חסר: {field}")
        for issue in report["issues"]:
            st.warning(issue)


if __name__ == "__main__":
    main()
