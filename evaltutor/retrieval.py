"""Rank policies and demonstrations separately so each has a fixed context budget."""

import numpy as np

from .api import DIMENSIONS, EMBED_MODEL, Unavailable, digest
from .grading import FIXED_EXAMPLES, FIXED_POLICIES
from .schemas import Case, Item, Policy, cases, policies

KS = (1, 3, 5)
TARGET_RECALL = 0.80


def query(item: Item) -> str:
    return f"Question: {item.question}\nTarget: {item.reference}\nReply: {item.response}"


def cosine(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Cannot rank a zero or non-finite embedding")
    return np.clip(matrix @ vector / norms, -1.0, 1.0)


def recall(relevant: list[str], ranked: list[str], k: int) -> float:
    return len(set(relevant).intersection(ranked[:k])) / len(set(relevant))


def select_k(scores: dict[int, float]) -> int:
    """Predeclared: smallest k reaching 80% mean recall, else best recall, ties to smaller k."""
    return next((k for k in KS if scores[k] >= TARGET_RECALL), max(KS, key=scores.get))


class Library:
    def __init__(self):
        self.rules = {p.id: p for p in policies()}
        self.examples = {ex.case_id: ex for ex in cases("development")}
        self.ids = list(self.rules) + list(self.examples)
        self.texts = [f"{p.title}. {p.text}" for p in self.rules.values()] + [
            query(ex.item) for ex in self.examples.values()
        ]

    def fingerprint(self, backend: str) -> str:
        return digest(
            [
                backend,
                EMBED_MODEL,
                DIMENSIONS,
                self.texts,
                KS,
                TARGET_RECALL,
                [ex.model_dump() for ex in self.examples.values()],
            ]
        )

    def index(self, api=None):
        if api is not None:
            self.matrix, stats = api.embed(self.texts)
            if len(np.unique(self.matrix, axis=0)) < len(self.texts):
                raise ValueError("Identical vectors for distinct documents")
            return stats
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.local = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.matrix = self.local.fit_transform(self.texts).toarray()
        return {}

    def rank(self, vector: np.ndarray, k: int, exclude_family: str = "") -> list[dict]:
        if not 1 <= k <= len(self.rules):
            raise ValueError("Invalid policy count")
        scores = cosine(self.matrix, vector)
        order = np.argsort(-scores, kind="stable")
        hits = [{"id": self.ids[i], "score": round(float(scores[i]), 6)} for i in order]
        rules = [h for h in hits if h["id"] in self.rules]
        examples = [
            h
            for h in hits
            if h["id"] in self.examples and self.examples[h["id"]].scenario != exclude_family
        ]
        return rules[:k] + examples[: len(FIXED_EXAMPLES)]

    def search(self, item: Item, k: int, api=None) -> tuple[list[dict], dict]:
        if api is None:
            vector = self.local.transform([query(item)]).toarray()[0]
            stats = {}
        else:
            vectors, stats = api.embed([query(item)])
            vector = vectors[0]
        try:
            return self.rank(vector, k), stats
        except ValueError:
            if api is None:
                raise
            raise Unavailable("invalid_context", stats) from None

    def context(self, method: str, k: int, hits: list[dict]) -> tuple[list[Policy], list[Case]]:
        if method == "zero":
            return [], []
        if method == "few":
            ids = list(FIXED_POLICIES[:k]) + list(FIXED_EXAMPLES)
        elif method == "rag":
            ids = [h["id"] for h in hits]
        else:
            raise ValueError("Unknown prompt strategy")
        rules = [self.rules[i] for i in ids if i in self.rules][:k]
        examples = [self.examples[i] for i in ids if i in self.examples]
        if len(rules) != k or len(examples) != len(FIXED_EXAMPLES):
            raise ValueError("Incomplete context")
        return rules, examples

    def development(self) -> dict:
        rankings = {}
        for i, ex in enumerate(self.examples.values(), start=len(self.rules)):
            hits = self.rank(self.matrix[i], max(KS), exclude_family=ex.scenario)
            rankings[ex.case_id] = [h["id"] for h in hits[: max(KS)]]
        scores = {
            k: float(
                np.mean(
                    [recall(ex.rule_ids, rankings[ex.case_id], k) for ex in self.examples.values()]
                )
            )
            for k in KS
        }
        return {"recall": scores, "k": select_k(scores), "rankings": rankings}
