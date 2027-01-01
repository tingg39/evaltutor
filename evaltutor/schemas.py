"""The grading boundary takes only an Item. Annotations stay in Case."""

import json
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
Label = Literal["correct", "incorrect", "needs_clarification"]
LABELS = get_args(Label)
METHODS = ("rules", "zero", "few", "rag")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Item(StrictModel):
    question: str = Field(min_length=1, max_length=240)
    reference: str = Field(min_length=1, max_length=200)
    response: str = Field(min_length=1, max_length=500)


class Case(Item):
    case_id: str = Field(pattern=r"^[DE]\d{3}$")
    scenario: str
    expected: Label
    category: str
    rule_ids: list[str] = Field(min_length=1)
    rationale: str

    @property
    def item(self) -> Item:
        return Item(question=self.question, reference=self.reference, response=self.response)


class Policy(StrictModel):
    id: str = Field(pattern=r"^R\d{2}$")
    topic: str
    title: str
    text: str


class Feedback(StrictModel):
    grade: Label
    intent: str
    explanation: str
    suggestion: str
    rule_ids: list[str]

    @field_validator("intent", "explanation", "suggestion")
    @classmethod
    def short_and_nonempty(cls, value: str) -> str:
        if not 0 < len(value) <= 240:
            raise ValueError("Expected one short phrase or sentence")
        return value

    @field_validator("rule_ids")
    @classmethod
    def unique_rules(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Duplicate rule citation")
        return value


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def cases(split: str) -> list[Case]:
    if split not in {"development", "evaluation"}:
        raise ValueError("Unknown split")
    return [Case.model_validate(row) for row in read_rows(DATA / f"{split}.jsonl")]


def policies() -> list[Policy]:
    return [Policy.model_validate(row) for row in read_rows(DATA / "knowledge_base.jsonl")]
