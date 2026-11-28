"""Pydantic schemas for the phase 2 chatbot.

Defines the data that moves between the parts of the system:

- PartialUserInfo: user details the LLM fills in gradually during the
  collection phase. Every field may be None and only basic types and
  allowed values are checked, so the schema stays compatible with
  Azure OpenAI Structured Outputs.
- UserInfo: the complete, validated user details required for the Q&A phase.
- CollectionTurn: the LLM's structured output for one collection turn.
- QuestionScope: the classifier's output, choosing which HMOs and tiers the
  knowledge-base context should include.
- Request and response models for the FastAPI endpoints.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Gender = Literal["זכר", "נקבה"]
HMOName = Literal["מכבי", "מאוחדת", "כללית"]
Tier = Literal["זהב", "כסף", "ארד"]
QuestionType = Literal["direct", "compare_tiers", "compare_hmos", "general"]


class PartialUserInfo(BaseModel):
    """User details collected so far. Any field may still be missing."""

    model_config = ConfigDict(extra="forbid")

    first_name: str | None
    last_name: str | None
    id_number: str | None
    gender: Gender | None
    age: int | None
    hmo_name: HMOName | None
    hmo_card_num: str | None
    tier: Tier | None


class UserInfo(BaseModel):
    """Complete, validated user details required for the Q&A phase."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    first_name: str = Field(min_length=2)
    last_name: str = Field(min_length=2)
    id_number: str = Field(pattern=r"^\d{9}$")
    gender: Gender
    age: int = Field(ge=0, le=120)
    hmo_name: HMOName
    hmo_card_num: str = Field(pattern=r"^\d{9}$")
    tier: Tier

    @field_validator("id_number")
    @classmethod
    def check_id_digit(cls, value: str) -> str:
        """Check the Israeli ID check digit (the last of the 9 digits)."""
        total = 0
        for i, ch in enumerate(value):
            n = int(ch) * (1 if i % 2 == 0 else 2)
            total += n if n < 10 else n - 9
        if total % 10 != 0:
            raise ValueError("invalid Israeli ID number (wrong check digit)")
        return value


class CollectionTurn(BaseModel):
    """The LLM's structured output for one turn of the collection phase."""

    model_config = ConfigDict(extra="forbid")

    reply: str
    user_info: PartialUserInfo
    confirmed: bool


class QuestionScope(BaseModel):
    """The classifier's decision on which knowledge-base context to send."""

    model_config = ConfigDict(extra="forbid")

    question_type: QuestionType


### API request and response models ###

MAX_MESSAGE_LENGTH = 2000
MAX_HISTORY_MESSAGES = 50


class ChatMessage(BaseModel):
    """One message in the conversation history kept by the client."""

    model_config = ConfigDict(extra="forbid")

    # Only user and assistant roles: the server adds its own system prompt,
    # so clients must not be able to send one.
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)


class CollectRequest(BaseModel):
    """Request for one turn of the collection phase."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_HISTORY_MESSAGES)
    user_info: PartialUserInfo


class CollectResponse(BaseModel):
    """Response for one turn of the collection phase.

    confirmed is True only when the user confirmed their details and they
    passed UserInfo validation, so the client can move to the Q&A phase.
    """

    reply: str
    user_info: PartialUserInfo
    confirmed: bool


class AskRequest(BaseModel):
    """Request for one question in the Q&A phase."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_HISTORY_MESSAGES)
    user_info: UserInfo


class AskResponse(BaseModel):
    """Response to one question in the Q&A phase."""

    reply: str
