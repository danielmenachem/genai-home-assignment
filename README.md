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
phase2/
  knowledge_base.py  Parse the HTML knowledge base and build LLM context
  models.py          Pydantic schemas: user details, LLM outputs, API models
  prompts.py         System prompts: collection, classifier, Q&A
  llm.py             Azure OpenAI calls (collection turn, classification, answer)
  api.py             FastAPI microservice (stateless)
  app.py             Streamlit chat interface (keeps the session state)
phase2_data/         Phase 2 knowledge base (HTML)
tests/               Phase 1 integration tests (call Azure) and phase 2 unit tests
```

## Setup

Requires Python 3.11+ (tested with 3.12 and 3.14).

```bash
uv venv
uv pip install -r requirements.txt
```

Create a `.env` file in the project root from the template and fill in the
values:

```bash
cp .env.example .env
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
- **Temperature 0:** extraction must be repeatable. With the default
  temperature, the same form sometimes produced different dates (02 vs 20).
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

A chatbot that answers questions about the medical services of Maccabi,
Meuhedet and Clalit, based on the HTML knowledge base and on the user's HMO
and membership tier. It has two phases:

1. **Collection:** the LLM collects the user's details in a conversation (no
   form), shows a summary and waits for explicit confirmation.
2. **Q&A:** the LLM answers questions from the knowledge base, for the user's
   own HMO and tier, or compares tiers and HMOs when asked.

### Run

Two terminals, from the project root:

```bash
# 1. The API (microservice)
uv run uvicorn phase2.api:app

# 2. The chat interface
uv run streamlit run phase2/app.py
```

The API documentation, where every endpoint can also be tried by hand, is at
http://127.0.0.1:8000/docs. During development, add `--reload` to restart the
API on every code change (the `.env` file is read only at startup).

The service is stateless, so it can run several worker processes:

```bash
uv run uvicorn phase2.api:app --workers 4
```

### Run the tests

The phase 2 tests do not call Azure (the LLM tests use a fake client):

```bash
uv run --with pytest python -m pytest tests/test_knowledge_base.py tests/test_models.py tests/test_llm.py tests/test_api.py
```

### Architecture

```
 Browser ── Streamlit (app.py) ──HTTP──▶ FastAPI (api.py) ──▶ Azure OpenAI
            keeps the history,           stateless:            GPT-4o
            user details, phase          llm.py, prompts.py,   GPT-4o mini
                                         knowledge_base.py
```

- **One stateless microservice.** The server stores nothing about users
  between requests. Every request carries the conversation history and the
  user's details, which the interface keeps in `st.session_state` (one
  session per browser tab).
- **Shared, read-only resources** are loaded once at startup (FastAPI
  lifespan): settings, one async Azure OpenAI client and the knowledge base.
  The client is closed explicitly at shutdown.
- **Concurrency:** the endpoints and the Azure OpenAI client are async, so
  while one request waits for Azure the server handles others. One client
  with a connection pool serves all requests. For more capacity, run more
  workers or more instances behind a load balancer.

### Endpoints

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | – | `{"status": "ok"}` |
| `POST /collect` | history + partial user details | reply, updated details, `confirmed` |
| `POST /ask` | history + confirmed user details | reply |

`/ask` requires complete, valid user details, so the Q&A phase cannot be
reached without them (FastAPI returns 422).

### How it works

**Knowledge base.** The six HTML files are parsed with BeautifulSoup into
categories, services, the benefits per HMO and tier, and the phone (with the
category's extension) and website of each HMO. The context sent to the model
is one list per HMO, one line per service:

```
### מכבי
- דיקור סיני (אקופונקטורה) [רפואה משלימה (רפואה אלטרנטיבית)] | כסף: 50% הנחה, עד 12 טיפולים בשנה | טלפון: ... שלוחה 10 | https://...
```

**Collection phase.** Each turn, the LLM (GPT-4o) returns structured output:
the reply, the details collected so far and whether the user confirmed. The
code lists the details that are still missing in the prompt, and validates
the details itself when the user confirms. If they are invalid, the LLM is
called again with the errors and asks the user to correct them.

**Q&A phase.** For each question:

1. A classifier (GPT-4o mini) decides the question type: `direct` (the
   user's own HMO and tier), `compare_tiers`, `compare_hmos` or `general`.
2. The code builds the context for that type. The HMO and tier always come
   from the validated user details, never from the model.
3. GPT-4o answers from that context only, in the user's language, and ends
   with the relevant phone number and extension.

### Design decisions

- **The model collects, the code validates.** `PartialUserInfo` is what the
  LLM fills (every field may be missing). `UserInfo` is the strict model
  (9-digit ID with a valid Israeli check digit, 9-digit card number,
  age 0–120). Confirmation only counts after `UserInfo` validation passes.
- **Gender** follows the binary values of the Israeli population registry
  (ID card).
- **Two models:** GPT-4o where quality matters (the conversation and the
  answers), GPT-4o mini for the short classification step.
- **All categories are always sent.** The first version let the classifier
  choose categories. In testing, the model missed related services in other
  categories (for example, the "pregnancy and birth" workshop for a pregnancy
  question). Because the knowledge base is small (about 5,500 characters for
  a direct question and 23,000 for a full HMO comparison), completeness was
  chosen over saving tokens. The classifier only decides the question type.
- **Flat context.** With one heading per category, the heading that matched
  the question made the model ignore the other categories. One line per
  service, with its category in brackets, fixed this.
- **HMO comparisons include all tiers,** so questions like "what do I get in
  Clalit gold?" can be answered.
- **The classifier gets the user's HMO and tier** (no identifying details),
  so it can tell that "what do I get in Clalit?" is a comparison for a
  Maccabi member.
- **The context is never empty.** "I want to quit smoking" was classified as
  a general message, sent without data, and the model invented benefits and a
  phone number. Every message now gets at least the user's own HMO and tier.
- **Graceful degradation:** if the classifier fails, the question is
  answered for the user's own HMO and tier instead of failing.
- **Safety:** clients can only send `user` and `assistant` messages, so they
  cannot inject a system prompt. The prompts treat user messages as data.
  Messages are limited to 2,000 characters and the history to 50 messages
  (the interface sends only the last 50).

### Error handling and logging

| Situation | Response |
|---|---|
| Invalid request | 422 (automatic, Pydantic) |
| Azure OpenAI unavailable, rate limited (429) or timed out | 503 with a friendly message |
| Unexpected error | 500 |

The Azure OpenAI client times out after 30 seconds per attempt and retries
twice. The interface shows a clear message for each error and keeps the
user's message.

Every request is logged with an id, path, status and latency, and the id is
returned in the `X-Request-ID` header. Every LLM call is logged with its
step, deployment, latency and token usage, and every question with its type,
HMO and tier. Logs never contain message content, ID numbers or card numbers.

### Known limitations and next steps

- Some answers still need prompt tuning: a related workshop is sometimes
  mentioned without its own phone extension, comparisons do not always state
  what the user gets today, and the bot occasionally refers to itself in the
  feminine form.
- The request id is not attached to the log lines written inside `llm.py`
  (possible with `contextvars`).
- No per-user rate limiting; a production version would add it (and return
  429 to the client).
- Answer quality was checked by hand against the knowledge base. An
  automated evaluation set of questions and expected facts would make prompt
  changes safer.