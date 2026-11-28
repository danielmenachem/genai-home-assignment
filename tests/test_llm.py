"""Tests for the phase 2 Azure OpenAI layer, using a fake client (no Azure calls)."""
import asyncio
from types import SimpleNamespace

import pytest
from openai import OpenAIError

from phase2.knowledge_base import load_knowledge_base
from phase2.llm import (
    LLMServiceError,
    Settings,
    answer_question,
    build_context,
    collect_turn,
    load_settings
)
from phase2.models import (
    AskRequest,
    CollectionTurn,
    CollectRequest,
    PartialUserInfo,
    QuestionScope,
    UserInfo
)

SETTINGS = Settings(
    endpoint="https://example.openai.azure.com",
    api_key="test-key",
    chat_deployment="gpt-4o",
    classifier_deployment="gpt-4o-mini"
)

VALID_USER = {
    "first_name": "דנה",
    "last_name": "כהן",
    "id_number": "012345678",
    "gender": "נקבה",
    "age": 30,
    "hmo_name": "מכבי",
    "hmo_card_num": "123456789",
    "tier": "כסף"
}

EMPTY_USER = {field: None for field in VALID_USER}

USER_MESSAGE = {"role": "user", "content": "שלום"}


class FakeClient:
    """Stands in for AsyncAzureOpenAI and returns queued outputs in order.

    Each output is a Pydantic object (for parse), a string (for create) or an
    exception to raise. Every call's arguments are recorded in `calls`.
    """

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
        self.chat = SimpleNamespace(completions=self)

    async def parse(self, **kwargs):
        return self._respond(kwargs, structured=True)

    async def create(self, **kwargs):
        return self._respond(kwargs, structured=False)

    def _respond(self, kwargs, structured):
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        if structured:
            message = SimpleNamespace(parsed=output, content=None)
        else:
            message = SimpleNamespace(parsed=None, content=output)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        )


def system_prompt(call: dict) -> str:
    return call["messages"][0]["content"]


def collection_turn(user_info: dict, confirmed: bool, reply: str = "reply") -> CollectionTurn:
    return CollectionTurn(
        reply=reply, user_info=PartialUserInfo(**user_info), confirmed=confirmed
    )


@pytest.fixture(scope="module")
def categories():
    return load_knowledge_base()


# --- Collection phase --------------------------------------------------------


def test_collect_turn_returns_details_collected_so_far():
    client = FakeClient([collection_turn({**EMPTY_USER, "first_name": "דנה"}, False)])
    request = CollectRequest(messages=[USER_MESSAGE], user_info=EMPTY_USER)

    response = asyncio.run(collect_turn(client, SETTINGS, request))

    assert response.confirmed is False
    assert response.user_info.first_name == "דנה"
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "gpt-4o"


def test_collect_turn_confirms_valid_details():
    client = FakeClient([collection_turn(VALID_USER, True)])
    request = CollectRequest(messages=[USER_MESSAGE], user_info=VALID_USER)

    response = asyncio.run(collect_turn(client, SETTINGS, request))

    assert response.confirmed is True
    assert len(client.calls) == 1


def test_collect_turn_rejects_invalid_confirmed_details():
    invalid = {**VALID_USER, "id_number": "12345678"}  # 8 digits
    client = FakeClient([
        collection_turn(invalid, True),
        # Even if the model claims confirmation again, the code must not accept it.
        collection_turn(invalid, True, reply="Please check your ID number"),
    ])
    request = CollectRequest(messages=[USER_MESSAGE], user_info=VALID_USER)

    response = asyncio.run(collect_turn(client, SETTINGS, request))

    assert response.confirmed is False
    assert response.reply == "Please check your ID number"
    assert len(client.calls) == 2
    assert "id_number" in system_prompt(client.calls[1])


def test_collection_prompt_lists_missing_details():
    client = FakeClient([collection_turn({**VALID_USER, "tier": None}, False)])
    request = CollectRequest(messages=[USER_MESSAGE], user_info={**VALID_USER, "tier": None})

    asyncio.run(collect_turn(client, SETTINGS, request))

    assert "Still missing: tier" in system_prompt(client.calls[0])


# --- Q&A phase ---------------------------------------------------------------


def test_answer_question_uses_classifier_then_answer_model(categories):
    client = FakeClient([QuestionScope(question_type="direct"), "50% הנחה"])
    request = AskRequest(messages=[USER_MESSAGE], user_info=VALID_USER)

    response = asyncio.run(answer_question(client, SETTINGS, categories, request))

    assert response.reply == "50% הנחה"
    assert client.calls[0]["model"] == "gpt-4o-mini"
    assert client.calls[1]["model"] == "gpt-4o"


def test_answer_question_falls_back_when_classifier_fails(categories):
    client = FakeClient([OpenAIError("classifier down"), "answer"])
    request = AskRequest(messages=[USER_MESSAGE], user_info=VALID_USER)

    response = asyncio.run(answer_question(client, SETTINGS, categories, request))

    assert response.reply == "answer"
    answer_prompt = system_prompt(client.calls[1])
    assert "### מכבי" in answer_prompt
    assert "### כללית" not in answer_prompt


def test_answer_question_raises_when_answer_model_fails(categories):
    client = FakeClient([QuestionScope(question_type="direct"), OpenAIError("down")])
    request = AskRequest(messages=[USER_MESSAGE], user_info=VALID_USER)

    with pytest.raises(LLMServiceError):
        asyncio.run(answer_question(client, SETTINGS, categories, request))


def test_answer_question_raises_on_empty_answer(categories):
    client = FakeClient([QuestionScope(question_type="direct"), ""])
    request = AskRequest(messages=[USER_MESSAGE], user_info=VALID_USER)

    with pytest.raises(LLMServiceError):
        asyncio.run(answer_question(client, SETTINGS, categories, request))


def test_classifier_gets_recent_history_and_no_personal_details(categories):
    history = [{"role": "user", "content": f"message {i}"} for i in range(10)]
    client = FakeClient([QuestionScope(question_type="direct"), "answer"])
    request = AskRequest(messages=history, user_info=VALID_USER)

    asyncio.run(answer_question(client, SETTINGS, categories, request))

    classifier_call, answer_call = client.calls
    assert len(classifier_call["messages"]) == 1 + 6  # system prompt + last 6
    assert len(answer_call["messages"]) == 1 + 10  # system prompt + full history
    prompt = system_prompt(classifier_call)
    assert "מכבי" in prompt
    assert VALID_USER["id_number"] not in prompt
    assert VALID_USER["first_name"] not in prompt


@pytest.mark.parametrize(
    ("question_type", "present", "absent"),
    [
        ("direct", ["### מכבי", "כסף:"], ["### כללית", "זהב:"]),
        ("compare_tiers", ["### מכבי", "זהב:", "כסף:", "ארד:"], ["### כללית"]),
        ("compare_hmos", ["### מכבי", "### מאוחדת", "### כללית", "זהב:"], []),
    ],
)
def test_build_context_scope(categories, question_type, present, absent):
    user = UserInfo(**VALID_USER)

    context = build_context(categories, QuestionScope(question_type=question_type), user)

    for text in present:
        assert text in context
    for text in absent:
        assert text not in context


def test_build_context_includes_all_categories(categories):
    user = UserInfo(**VALID_USER)

    context = build_context(categories, QuestionScope(question_type="direct"), user)

    # The pregnancy workshop sits in another category but must still be sent.
    assert "הריון ולידה [סדנאות בריאות]" in context


def test_build_context_general_message_still_gets_user_context(categories):
    # Without any context the model invented benefits for "I want to quit smoking".
    user = UserInfo(**VALID_USER)

    general = build_context(categories, QuestionScope(question_type="general"), user)
    direct = build_context(categories, QuestionScope(question_type="direct"), user)

    assert general == direct
    assert "הפסקת עישון [סדנאות בריאות]" in general


# --- Settings ----------------------------------------------------------------


def test_load_settings_reports_missing_variable(monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)

    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        load_settings()
