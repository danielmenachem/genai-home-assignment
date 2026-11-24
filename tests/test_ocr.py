from pathlib import Path

from dotenv import load_dotenv

from phase1.ocr import analyze_document


def test_ocr_reads_national_insurance_form() -> None:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")
    form_path = project_root / "phase1_data" / "283_raw.pdf"

    result = analyze_document(form_path)

    assert result.content.strip(), "Azure OCR returned no text."
    normalized_text = " ".join(result.content.split())
    assert "ביטוח לאומי" in normalized_text, "Expected form heading was not found."


def test_ocr_reads_filled_value() -> None:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")
    form_path = project_root / "phase1_data" / "283_ex1.pdf"

    expected_value = "אבן יהודה"

    result = analyze_document(form_path)

    value_start = result.content.find("אבן")

    if value_start >= 0:
        context = result.content[max(0, value_start - 60):value_start + 60]
        print(repr(context))

    print("Tables detected:", len(result.tables or []))

    normalized_text = " ".join(result.content.split())
    assert expected_value in normalized_text, "OCR missed the expected filled value."
