"""Azure OpenAI calls for the phase 2 chatbot.

The API layer calls two operations:

- collect_turn: one turn of the user-details collection phase.
- answer_question: classifies a question, builds the matching knowledge-base
  context and answers it.

Every function receives the client, settings and knowledge base as
arguments, so the module keeps no per-user state and can be tested with a
fake client.
"""

import logging
import os
import time
from dataclasses import dataclass

from openai import AsyncAzureOpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

from phase2.knowledge_base import HMOS, TIERS, Category, format_context
from phase2.models import (
    AskRequest,
    AskResponse,
    ChatMessage,
    CollectionTurn,
    CollectRequest,
    CollectResponse,
    PartialUserInfo,
    QuestionScope,
    UserInfo
)
from phase2.prompts import (
    build_classifier_prompt,
    build_collection_prompt,
    build_qa_prompt
)

logger = logging.getLogger(__name__)

API_VERSION = "2024-10-21"
REQUEST_TIMEOUT_SECONDS = 30.0
MAX_RETRIES = 2

# The classifier only needs recent messages to understand follow-up questions.
CLASSIFIER_HISTORY_MESSAGES = 6

CLASSIFIER_TEMPERATURE = 0.0
CHAT_TEMPERATURE = 0.2

# Used when the classifier fails: answer about the user's own HMO and tier,
# with all categories (an empty list means "not sure which category").
DEFAULT_SCOPE = QuestionScope(question_type="direct", categories=[])


class LLMServiceError(Exception):
    """Azure OpenAI could not produce a usable response."""



# Settings and client


@dataclass(frozen=True)
class Settings:
    """Azure OpenAI connection details, read once at startup."""

    endpoint: str
    api_key: str
    chat_deployment: str  # GPT-4o: collection and answers
    classifier_deployment: str  # GPT-4o mini: question classification

  
def load_settings() -> Settings:
    """Read the settings from environment variables.

    Raises:
        RuntimeError: If a required variable is missing.
    """
    try:
        return Settings(
            endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_KEY"],
            chat_deployment=os.environ["AZURE_OPENAI_GPT4O_DEPLOYMENT"],
            classifier_deployment=os.environ["AZURE_OPENAI_GPT4O_MINI_DEPLOYMENT"]
        )
    except KeyError as error:
        raise RuntimeError(f"Missing environment variable: {error}") from error


def create_client(settings: Settings) -> AsyncAzureOpenAI:
    """Create the async Azure OpenAI client shared by all requests."""

    return AsyncAzureOpenAI(
        azure_endpoint=settings.endpoint,
        api_key=settings.api_key,
        api_version=API_VERSION,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES
    )



# Calling the model


def _build_messages(system_prompt: str, history: list[ChatMessage]) -> list[dict]:
    """Put the server's system prompt before the client's conversation."""

    return [{"role": "system", "content": system_prompt}] + [
        {"role": message.role, "content": message.content} for message in history
    ]


async def _chat_llm(
    client: AsyncAzureOpenAI,
    *,
    deployment: str,
    messages: list[dict],
    temperature: float
) -> str:
    """Call Azure OpenAI for a text answer.

    Raises:
        LLMServiceError: For any failure, after the SDK's retries.
    """

    start = time.perf_counter()
    try:
        response = await client.chat.completions.create(
            model=deployment, messages=messages, temperature=temperature
        )
    except OpenAIError as error:
        logger.exception("LLM answer call failed: error=%s", type(error).__name__)
        raise LLMServiceError("LLM answer call failed") from error

    latency_ms = (time.perf_counter() - start) * 1000
    choice = response.choices[0]
    usage = response.usage
    logger.info(
        "LLM answer call completed: deployment=%s latency_ms=%.0f "
        "prompt_tokens=%s completion_tokens=%s finish_reason=%s",
        deployment,
        latency_ms,
        usage.prompt_tokens if usage else None,
        usage.completion_tokens if usage else None,
        choice.finish_reason
    )

    if choice.finish_reason == "content_filter":
        logger.warning("LLM chat response blocked by content filter")
        raise LLMServiceError("Response blocked by content filter")

    message = choice.message
    if not message.content:
        logger.error("LLM returned an empty answer")
        raise LLMServiceError("Azure OpenAI returned an empty answer")

    return message.content


async def _parse_llm(
    client: AsyncAzureOpenAI,
    *,
    deployment: str,
    messages: list[dict],
    temperature: float,
    response_format: type[BaseModel]
) -> BaseModel:
    """Call Azure OpenAI for structured output and return the parsed object.

    Raises:
        LLMServiceError: For any failure, after the SDK's retries.
    """
    
    start = time.perf_counter()
    try:
        response = await client.chat.completions.parse(
            model=deployment,
            messages=messages,
            temperature=temperature,
            response_format=response_format
        )
    except OpenAIError as error:
        logger.exception(
            "LLM parse call failed: output=%s error=%s",
            response_format.__name__, type(error).__name__
        )
        raise LLMServiceError("LLM parse call failed") from error
    
    latency_ms = (time.perf_counter() - start) * 1000
    usage = response.usage
    logger.info(
        "LLM parse call completed: deployment=%s output=%s latency_ms=%.0f "
        "prompt_tokens=%s completion_tokens=%s",
        deployment,
        response_format.__name__,
        latency_ms,
        usage.prompt_tokens if usage else None,
        usage.completion_tokens if usage else None
    )

    parsed = response.choices[0].message.parsed
    if parsed is None:
        logger.error(
            "LLM returned no structured output: output=%s",
            response_format.__name__
        )
        raise LLMServiceError("LLM returned no structured output")
    return parsed



# Collection phase


def _validation_errors(user_info: PartialUserInfo) -> list[str]:
    """Return readable problems that keep user_info from being a valid UserInfo."""

    try:
        UserInfo.model_validate(user_info.model_dump())
    except ValidationError as error:
        errors = []
        for item in error.errors():
            field = item["loc"][0]
            errors.append(f"{field}: {item['msg']}")
        return errors
    return []


async def _run_collection_turn(
    client: AsyncAzureOpenAI,
    settings: Settings,
    history: list[ChatMessage],
    user_info: PartialUserInfo,
    validation_errors: list[str] | None = None
) -> CollectionTurn:
    """Ask the LLM for the next collection turn."""

    prompt = build_collection_prompt(user_info, validation_errors)
    return await _parse_llm(
        client,
        deployment=settings.chat_deployment,
        messages=_build_messages(prompt, history),
        temperature=CHAT_TEMPERATURE,
        response_format=CollectionTurn
    )


async def collect_turn(
    client: AsyncAzureOpenAI,
    settings: Settings,
    request: CollectRequest
) -> CollectResponse:
    """Run one turn of the collection phase.

    The LLM runs the conversation. When it reports that the user confirmed,
    the details are validated in code. If they are invalid, the LLM is called
    again with the errors so it can ask the user to correct them.
    """

    turn = await _run_collection_turn(
        client, settings, request.messages, request.user_info
    )
    if not turn.confirmed:
        return CollectResponse(
            reply=turn.reply, user_info=turn.user_info, confirmed=False
        )

    errors = _validation_errors(turn.user_info)
    if not errors:
        logger.info(
            "User details confirmed: hmo=%s tier=%s",
            turn.user_info.hmo_name,
            turn.user_info.tier
        )
        return CollectResponse(
            reply=turn.reply, user_info=turn.user_info, confirmed=True
        )

    # Log only which fields failed, dropping their values.
    failed_fields = sorted({error.split(":")[0] for error in errors})
    logger.warning("Confirmed details failed validation: fields=%s", failed_fields)

    retry = await _run_collection_turn(
        client, settings, request.messages, turn.user_info, errors
    )
    return CollectResponse(
        reply=retry.reply, user_info=retry.user_info, confirmed=False
    )



# Q&A phase


async def classify_question(
    client: AsyncAzureOpenAI,
    settings: Settings,
    categories: list[Category],
    history: list[ChatMessage]
) -> QuestionScope:
    """Decide which part of the knowledge base the latest question needs.

    A classifier failure does not fail the request: it falls back to
    DEFAULT_SCOPE, which answers about the user's own HMO and tier.
    """

    prompt = build_classifier_prompt(categories)
    try:
        scope = await _parse_llm(
            client,
            deployment=settings.classifier_deployment,
            messages=_build_messages(prompt, history[-CLASSIFIER_HISTORY_MESSAGES:]),
            temperature=CLASSIFIER_TEMPERATURE,
            response_format=QuestionScope
        )
    except LLMServiceError:
        logger.warning("Classifier failed, using the default scope")
        return DEFAULT_SCOPE

    return scope


def build_context(
    categories: list[Category],
    scope: QuestionScope,
    user_info: UserInfo
) -> str:
    """Turn the classifier's decision into knowledge-base text for the answer.

    The user's HMO and tier always come from the validated user_info, never
    from the classifier.
    """

    if scope.question_type == "general":
        return ""

    if scope.question_type == "compare_tiers":
        hmos, tiers = [user_info.hmo_name], list(TIERS)
    elif scope.question_type == "compare_hmos":
        hmos, tiers = list(HMOS), list(TIERS)  # sending all tiers in that case
    else:  # "direct"
        hmos, tiers = [user_info.hmo_name], [user_info.tier]

    # An empty list from the classifier means "not sure": include everything.
    category_names = scope.categories or None
    try:
        return format_context(categories, hmos, tiers, category_names)
    except ValueError:
        logger.warning(
            "Classifier returned unknown categories, using all categories: %s",
            scope.categories
        )
        return format_context(categories, hmos, tiers)


async def answer_question(
    client: AsyncAzureOpenAI,
    settings: Settings,
    categories: list[Category],
    request: AskRequest
) -> AskResponse:
    """Answer the latest question in the Q&A phase."""

    scope = await classify_question(client, settings, categories, request.messages)
    context = build_context(categories, scope, request.user_info)
    logger.info(
        "Question classified: type=%s categories=%s hmo=%s tier=%s",
        scope.question_type,
        scope.categories,
        request.user_info.hmo_name,
        request.user_info.tier
    )

    prompt = build_qa_prompt(request.user_info, context)
    reply = await _chat_llm(
        client,
        deployment=settings.chat_deployment,
        messages=_build_messages(prompt, request.messages),
        temperature=CHAT_TEMPERATURE
    )
    return AskResponse(reply=reply)
