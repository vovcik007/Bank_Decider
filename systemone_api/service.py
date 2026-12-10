"""Conversion between /v1/systemone requests and Decider rows, plus response assembly."""
from typing import Protocol

from schemas import (
    AnswerSpec,
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    QuestionSpec,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneRequest,
    SystemOneResponse,
    UsageInfo,
)

NOUL_OPTIONS = [
    {"key": "true", "description": "Так"},
    {"key": "false", "description": "Ні"},
]


class DeciderScorer(Protocol):
    model_name: str

    def score_batch(self, rows: list[dict]) -> tuple[list[list[float]], int]:
        """Return (probabilities_per_row, total_input_tokens) for encoded rows."""
        ...


def question_to_decider_row(state: str, question: QuestionSpec) -> dict:
    """Convert a SystemOne question into the (state, question, options) format."""
    if isinstance(question, NoulQuestion):
        options = [dict(opt) for opt in NOUL_OPTIONS]
    elif isinstance(question, ChoiceQuestion):
        options = [{"key": key, "description": desc} for key, desc in question.criteria.items()]
    elif isinstance(question, ScoreQuestion):
        options = [{"key": str(i), "description": desc} for i, desc in enumerate(question.criteria)]
    else:
        raise ValueError(f"Unsupported question type: {type(question)}")

    return {
        "state": state,
        "question": question.instructions,
        "options": options,
    }


def build_answer(question: QuestionSpec, options: list[dict], probs: list[float]) -> AnswerSpec:
    """Build a typed SystemOne answer from model option probabilities."""
    if len(probs) != len(options):
        raise ValueError(f"Expected {len(options)} probabilities, got {len(probs)}.")

    if isinstance(question, NoulQuestion):
        true_idx = next(i for i, opt in enumerate(options) if opt["key"] == "true")
        return NoulAnswer(noul=float(probs[true_idx]))

    if isinstance(question, ChoiceQuestion):
        keys = [opt["key"] for opt in options]
        best_idx = max(range(len(probs)), key=probs.__getitem__)
        prob_map = {key: float(p) for key, p in zip(keys, probs)}
        return ChoiceAnswer(
            choice=keys[best_idx],
            probabilities=prob_map,
            confidence=float(probs[best_idx]),
        )

    if isinstance(question, ScoreQuestion):
        best_idx = max(range(len(probs)), key=probs.__getitem__)
        expected_score = sum(i * float(p) for i, p in enumerate(probs))
        prob_map = {str(i): float(p) for i, p in enumerate(probs)}
        legend = {str(i): desc for i, desc in enumerate(question.criteria)}
        return ScoreAnswer(
            score=expected_score,
            confidence=float(probs[best_idx]),
            probabilities=prob_map,
            legend=legend,
        )

    raise ValueError(f"Unsupported question type: {type(question)}")


def run_systemone(request: SystemOneRequest, scorer: DeciderScorer) -> SystemOneResponse:
    """Execute all questions in a SystemOneRequest and build the structured response."""
    names = list(request.questions.keys())
    questions = [request.questions[name] for name in names]
    rows = [question_to_decider_row(request.state, q) for q in questions]

    all_probs, input_tokens = scorer.score_batch(rows)
    if len(all_probs) != len(rows):
        raise RuntimeError(f"Scorer returned {len(all_probs)} results for {len(rows)} questions.")

    answers = {
        name: build_answer(q, row["options"], probs)
        for name, q, row, probs in zip(names, questions, rows, all_probs)
    }
    return SystemOneResponse(
        model=scorer.model_name,
        answers=answers,
        usage=UsageInfo(input_tokens=input_tokens, output_tokens=0),
    )
