# GenAI Developer Assessment – Solution

Solution for the KPMG GenAI developer home assignment.
The original task description is in [ASSIGNMENT.md](ASSIGNMENT.md).

## Project structure

```
phase1/
  app.py             Streamlit UI: upload a form, show the extracted JSON
  ocr.py             Azure Document Intelligence (prebuilt-layout) OCR
  extract.py         Field extraction with Azure OpenAI (structured output)
  validation.py      Completeness and accuracy checks
  logging_setup.py   Shared logging configuration
  main.py            Command-line run over the sample forms
phase1_data/         Sample forms (283_ex4_en.pdf added for English testing)
phase2/              Phase 2 (in progress)
phase2_data/         Phase 2 knowledge base
tests/               Integration tests (call Azure)
```

## Setup

Requires Python 3.10+ (tested with 3.12).

```bash
uv venv
uv pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
AZURE_DI_ENDPOINT=
AZURE_DI_KEY=
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_KEY=
AZURE_OPENAI_GPT4O_DEPLOYMENT=
AZURE_OPENAI_GPT4O_MINI_DEPLOYMENT=
```

## Phase 1: Field extraction

### Run the app

```bash
uv run python -m streamlit run phase1/app.py
```

Upload a PDF or JPG form. The app shows the extracted JSON, with a
collapsible **validation results** section below it.

### Run from the command line

```bash
uv run python -m phase1.main
```

Set `LOG_LEVEL=DEBUG` to also log the raw OCR text.

### Run the tests

The tests call Azure, so the `.env` file is required.

```bash
uv run --with pytest python -m pytest tests
```

### How it works

1. **OCR:** Document Intelligence (`prebuilt-layout`) reads the form,
   including tables and selection marks.
2. **Extraction:** the OCR text, the address table and the selected
   checkbox labels are sent to Azure OpenAI, which returns the required
   JSON schema (structured output).
3. **Post-processing:** health fund from checkboxes, phone normalization.
4. **Validation:** a completeness and accuracy report is shown next to
   the JSON. The JSON itself keeps the exact required format.

### Validation

- **Completeness:** percentage of required fields that are filled, and
  a list of the missing ones. Required fields: name, ID, gender, date of
  birth, street, house number, city, postal code, mobile phone, date of
  injury, accident description, injured body part, signature, and form
  filling date.
- **Accuracy:** ID length and check digit, phone prefix and length,
  valid and non-future dates, age between 0 and 120, date order
  (birth ≤ injury ≤ form filling ≤ clinic receipt), and time format.

The provided sample forms contain invalid data (for example, 10-digit
IDs), so warnings on them are expected and show that the checks work.

### Design decisions

- **Model:** `gpt-4o-mini` is used for extraction to keep costs low.
  It extracts all sample forms correctly.
- **Phone numbers:** assumed to be Israeli numbers starting with 0
  (confirmed). The form has a printed mark above the first digit box,
  which OCR sometimes reads as 6 or 8, so a leading 6 or 8 is
  normalized to 0 in code.
- **Signature:** OCR places the applicant name right before the
  signature label. The prompt describes the order of section 4, so the
  applicant name isn't mistaken for a signature.
- **Nature of accident / medical diagnoses:** both fields map to the same
  form field (confirmed) and receive the same value: up to two codes of
  up to 4 digits.
- **Languages:** `phase1_data/283_ex4_en.pdf` was created from the blank
  form to test English extraction, and all fields are extracted
  correctly. Checkbox fields (gender, accident location, health fund)
  return the printed Hebrew label.
- **Logging:** requests to OCR and Azure OpenAI and validation issues
  are logged. Logs contain field names only, never personal values.

## Phase 2: Medical services chatbot

In progress.