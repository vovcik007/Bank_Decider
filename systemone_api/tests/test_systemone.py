"""Tests for POST /v1/systemone covering valid requests, permutations, and validation errors."""
import math
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app import create_app
from schemas import SystemOneResponse


class DeterministicMockScorer:
    """Deterministic scorer that assigns logits based on option descriptions."""

    def __init__(self, weights_by_description: dict[str, float] | None = None, temperature: float = 1.0):
        self.model_name = "mock-decider-2b"
        self.weights = weights_by_description or {}
        self.temperature = temperature

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        total = sum(exps)
        return [e / total for e in exps]

    def score_batch(self, rows: list[dict]) -> tuple[list[list[float]], int]:
        all_probs: list[list[float]] = []
        total_tokens = 0
        for row in rows:
            # Approximate token count deterministically from state + question + descriptions.
            text_len = len(row["state"].split()) + len(row["question"].split())
            text_len += sum(len(opt["description"].split()) for opt in row["options"])
            total_tokens += text_len

            logits = [
                self.weights.get(opt["description"], -0.5 * idx) / self.temperature
                for idx, opt in enumerate(row["options"])
            ]
            all_probs.append(self._softmax(logits))
        return all_probs, total_tokens


METHODYCHKA_REQUEST = {
    "model": "jev-latest",
    "state": (
        "Вітаю! З мене двічі списали оплату за місячну підписку. "
        "Поверніть, будь ласка, зайве. Акаунт працює нормально, але я вже "
        "третій день не можу до вас додзвонитися."
    ),
    "questions": {
        "department": {
            "type": "choice",
            "instructions": "Яка команда має обробити цей запит?",
            "criteria": {
                "billing": "Рахунки, оплати, повернення коштів",
                "technical": "Баги, збої, помилки системи",
                "sales": "Ціни, нові контракти",
                "other": "Усе інше",
            },
        },
        "frustration": {
            "type": "score",
            "instructions": "Наскільки клієнт роздратований?",
            "criteria": [
                "Спокійний, нейтральний тон",
                "Помірне невдоволення",
                "Сильне роздратування або погрози піти",
            ],
        },
        "wants_refund": {
            "type": "noul",
            "instructions": "Клієнт явно просить повернути кошти?",
        },
    },
}


@pytest.fixture
def client() -> TestClient:
    scorer = DeterministicMockScorer(
        weights_by_description={
            "Рахунки, оплати, повернення коштів": 3.5,
            "Баги, збої, помилки системи": 0.1,
            "Ціни, нові контракти": -1.0,
            "Усе інше": -0.3,
            "Спокійний, нейтральний тон": 0.0,
            "Помірне невдоволення": 2.2,
            "Сильне роздратування або погрози піти": 1.2,
            "Так": 3.8,
            "Ні": -0.1,
        }
    )
    return TestClient(create_app(scorer=scorer))


def test_methodychka_request_valid(client: TestClient) -> None:
    response = client.post("/v1/systemone", json=METHODYCHKA_REQUEST)
    assert response.status_code == 200

    payload = response.json()
    parsed = SystemOneResponse.model_validate(payload)

    assert set(parsed.answers.keys()) == set(METHODYCHKA_REQUEST["questions"].keys())
    assert parsed.usage.output_tokens == 0
    assert parsed.usage.input_tokens > 0

    # choice
    dept = parsed.answers["department"]
    assert dept.type == "choice"
    assert dept.choice == "billing"
    assert set(dept.probabilities.keys()) == {"billing", "technical", "sales", "other"}
    assert sum(dept.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert dept.confidence == pytest.approx(dept.probabilities[dept.choice], abs=1e-6)

    # score
    frust = parsed.answers["frustration"]
    assert frust.type == "score"
    assert set(frust.probabilities.keys()) == {"0", "1", "2"}
    assert set(frust.legend.keys()) == {"0", "1", "2"}
    assert frust.legend == {
        "0": "Спокійний, нейтральний тон",
        "1": "Помірне невдоволення",
        "2": "Сильне роздратування або погрози піти",
    }
    assert sum(frust.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    expected_score = sum(i * frust.probabilities[str(i)] for i in range(3))
    assert frust.score == pytest.approx(expected_score, abs=1e-6)
    assert frust.confidence == pytest.approx(max(frust.probabilities.values()), abs=1e-6)

    # noul
    refund = parsed.answers["wants_refund"]
    assert refund.type == "noul"
    assert 0.0 <= refund.noul <= 1.0
    assert refund.noul > 0.9


def test_new_keys_and_permuted_options(client: TestClient) -> None:
    req_a = {
        "model": "jev-latest",
        "state": "Платіж сестра відправила ще зранку, у мене його досі немає.",
        "questions": {
            "route_custom": {
                "type": "choice",
                "instructions": "Яка основна мета звернення?",
                "criteria": {
                    "app_problem": "Клієнт має проблему зі входом або роботою застосунку",
                    "payment_tracking": "Клієнт хоче з’ясувати статус переказу, який не отримав",
                    "need_receipt": "Клієнт хоче отримати довідку або виписку",
                },
            },
            "urgency": {
                "type": "score",
                "instructions": "Який рівень терміновості?",
                "criteria": ["Низька", "Середня", "Висока", "Критична"],
            },
        },
    }
    req_b = {
        "model": "jev-latest",
        "state": req_a["state"],
        "questions": {
            "route_custom": {
                "type": "choice",
                "instructions": "Яка основна мета звернення?",
                "criteria": {
                    "need_receipt": "Клієнт хоче отримати довідку або виписку",
                    "payment_tracking": "Клієнт хоче з’ясувати статус переказу, який не отримав",
                    "app_problem": "Клієнт має проблему зі входом або роботою застосунку",
                },
            },
            "urgency": {
                "type": "score",
                "instructions": "Який рівень терміновості?",
                "criteria": ["Низька", "Середня", "Висока", "Критична"],
            },
        },
    }

    scorer = DeterministicMockScorer(
        weights_by_description={
            "Клієнт має проблему зі входом або роботою застосунку": -0.5,
            "Клієнт хоче з’ясувати статус переказу, який не отримав": 3.0,
            "Клієнт хоче отримати довідку або виписку": 0.2,
            "Низька": 0.1,
            "Середня": 1.0,
            "Висока": 2.0,
            "Критична": 0.5,
        }
    )
    local_client = TestClient(create_app(scorer=scorer))

    res_a = local_client.post("/v1/systemone", json=req_a)
    res_b = local_client.post("/v1/systemone", json=req_b)
    assert res_a.status_code == 200
    assert res_b.status_code == 200

    body_a = SystemOneResponse.model_validate(res_a.json())
    body_b = SystemOneResponse.model_validate(res_b.json())

    assert body_a.usage.output_tokens == 0
    assert body_b.usage.output_tokens == 0

    ans_a = body_a.answers["route_custom"]
    ans_b = body_b.answers["route_custom"]
    assert ans_a.choice == "payment_tracking"
    assert ans_b.choice == "payment_tracking"
    for key in req_a["questions"]["route_custom"]["criteria"]:
        assert ans_a.probabilities[key] == pytest.approx(ans_b.probabilities[key], abs=1e-6)
    assert sum(ans_a.probabilities.values()) == pytest.approx(1.0, abs=1e-6)

    urg = body_a.answers["urgency"]
    assert set(urg.probabilities.keys()) == {"0", "1", "2", "3"}
    assert sum(urg.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert urg.score == pytest.approx(sum(i * urg.probabilities[str(i)] for i in range(4)), abs=1e-6)


@pytest.mark.parametrize(
    "bad_questions",
    [
        {
            "empty_choice": {
                "type": "choice",
                "instructions": "Оберіть клас",
                "criteria": {},
            }
        },
        {
            "empty_score": {
                "type": "score",
                "instructions": "Оцініть рівень",
                "criteria": [],
            }
        },
        {
            "single_choice": {
                "type": "choice",
                "instructions": "Лише один варіант",
                "criteria": {"only": "Один опис"},
            }
        },
        {
            "unknown_type_question": {
                "type": "ranking",
                "instructions": "Невідомий тип",
                "criteria": ["a", "b"],
            }
        },
        {},
    ],
)
def test_invalid_requests_return_validation_error(client: TestClient, bad_questions: dict) -> None:
    response = client.post(
        "/v1/systemone",
        json={
            "model": "jev-latest",
            "state": "Тестове звернення клієнта.",
            "questions": bad_questions,
        },
    )
    assert response.status_code == 422


def test_empty_state_returns_validation_error(client: TestClient) -> None:
    response = client.post(
        "/v1/systemone",
        json={
            "model": "jev-latest",
            "state": "   ",
            "questions": {
                "wants_refund": {
                    "type": "noul",
                    "instructions": "Клієнт просить повернути кошти?",
                }
            },
        },
    )
    assert response.status_code == 422
