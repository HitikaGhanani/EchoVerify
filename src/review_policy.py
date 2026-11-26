"""Score fusion and review decisions shared by the app and the evaluation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from scipy.special import expit

@dataclass(frozen=True)
class ReviewPolicy:
    raw_weight: float
    trimmed_weight: float
    intercept: float
    binary_cutoff: float
    lower_cutoff: float
    upper_cutoff: float

    @classmethod
    def load(cls, path: Path) -> ReviewPolicy:
        return cls(**json.loads(path.read_text(encoding="utf-8"))["policy"])

    def score(self, raw_logit, trimmed_logit):
        return expit(self.intercept + self.raw_weight * raw_logit
                     + self.trimmed_weight * trimmed_logit)

    def decide(self, score: float) -> str:
        if score >= self.upper_cutoff:
            return "Synthetic cues flagged"
        if score < self.lower_cutoff:
            return "Low synthetic score"
        return "Needs review"
