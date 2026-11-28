"""FastAPI microservice for the phase 2 chatbot.

The service is stateless: every request carries the conversation history and
the user's details, which the client keeps. The server only holds shared,
read-only resources loaded at startup: settings, the Azure OpenAI client and
the knowledge base.
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from phase2.knowledge_base import load_knowledge_base
from phase2.llm import LLMServiceError, answer_question, collect_turn, create_client, load_settings
from phase2.models import AskRequest, AskResponse, CollectRequest, CollectResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load shared resources at startup and close the client at shutdown."""

    load_dotenv()
    settings = load_settings()
    app.state.settings = settings
    app.state.client = create_client(settings)
    app.state.categories = load_knowledge_base()
    logger.info("Service started")

    yield

    await app.state.client.close()
    logger.info("Service stopped")


app = FastAPI(title="HMO Services Chatbot", lifespan=lifespan)


@app.exception_handler(LLMServiceError)
async def llm_service_error_handler(request: Request, error: LLMServiceError) -> JSONResponse:
    """Return 503 code when Azure OpenAI could not produce a response."""

    logger.error("Request failed: path=%s error=%s", request.url.path, error)
    return JSONResponse(
        status_code=503,
        content={
            "detail": "The service is temporarily unavailable. Please try again."
        }
    )


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every request with its status code and duration."""

    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()

    response = await call_next(request)

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "Request handled: id=%s method=%s path=%s status=%s latency_ms=%.0f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        latency_ms
    )
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health")
async def health() -> dict:
    """Report that the service is running."""

    return {"status": "ok"}


@app.post("/collect")
async def collect(body: CollectRequest, request: Request) -> CollectResponse:
    """Run one turn of the user-details collection phase."""

    state = request.app.state
    return await collect_turn(state.client, state.settings, body)


@app.post("/ask")
async def ask(body: AskRequest, request: Request) -> AskResponse:
    """Answer one question in the Q&A phase."""

    state = request.app.state
    return await answer_question(state.client, state.settings, state.categories, body)
