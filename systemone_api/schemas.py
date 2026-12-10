"""Pydantic request and response schemas for POST /v1/systemone."""
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _require_non_empty_text(value: str, field_name: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


class ChoiceQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"]
    instructions: str
    criteria: dict[str, str]

    @field_validator("instructions")
    @classmethod
    def validate_instructions(cls, v: str) -> str:
        return _require_non_empty_text(v, "instructions")

    @field_validator("criteria")
    @classmethod
    def validate_criteria(cls, v: dict[str, str]) -> dict[str, str]:
        if not 2 <= len(v) <= 12:
            raise ValueError("choice criteria must contain between 2 and 12 options.")
        for key, desc in v.items():
            _require_non_empty_text(key, "criteria key")
            _require_non_empty_text(desc, f"criteria[{key!r}]")
        return v


class ScoreQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["score"]
    instructions: str
    criteria: list[str]

    @field_validator("instructions")
    @classmethod
    def validate_instructions(cls, v: str) -> str:
        return _require_non_empty_text(v, "instructions")

    @field_validator("criteria")
    @classmethod
    def validate_criteria(cls, v: list[str]) -> list[str]:
        if not 2 <= len(v) <= 12:
            raise ValueError("score criteria must contain between 2 and 12 levels.")
        for idx, desc in enumerate(v):
            _require_non_empty_text(desc, f"criteria[{idx}]")
        return v


class NoulQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"]
    instructions: str

    @field_validator("instructions")
    @classmethod
    def validate_instructions(cls, v: str) -> str:
        return _require_non_empty_text(v, "instructions")


QuestionSpec = Annotated[
    Union[ChoiceQuestion, ScoreQuestion, NoulQuestion],
    Field(discriminator="type"),
]


class SystemOneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "bank-decider"
    state: str
    questions: dict[str, QuestionSpec]

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        return _require_non_empty_text(v, "model")

    @field_validator("state")
    @classmethod
    def validate_state(cls, v: str) -> str:
        return _require_non_empty_text(v, "state")

    @field_validator("questions")
    @classmethod
    def validate_questions(cls, v: dict[str, QuestionSpec]) -> dict[str, QuestionSpec]:
        if not v:
            raise ValueError("questions must contain at least one question.")
        for q_name in v:
            _require_non_empty_text(q_name, "question name")
        return v


class ChoiceAnswer(BaseModel):
    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float


class ScoreAnswer(BaseModel):
    type: Literal["score"] = "score"
    score: float
    confidence: float
    probabilities: dict[str, float]
    legend: dict[str, str]


class NoulAnswer(BaseModel):
    type: Literal["noul"] = "noul"
    noul: float


AnswerSpec = Annotated[
    Union[ChoiceAnswer, ScoreAnswer, NoulAnswer],
    Field(discriminator="type"),
]


class UsageInfo(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: Literal[0] = 0


class SystemOneResponse(BaseModel):
    model: str
    answers: dict[str, AnswerSpec]
    usage: UsageInfo
