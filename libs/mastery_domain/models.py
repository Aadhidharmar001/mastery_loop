"""Domain Data Models for MasteryLoop.

Defines high-level dataclasses used across services and the domain library.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from libs.mastery_domain.irt import ItemParameters, Response, AbilityEstimate


@dataclass
class Item:
    """An assessment question in the item bank."""
    item_id: str
    item_code: str
    stem: str
    content_area: str  # fundamentals, application, analysis, synthesis
    parameters: Optional[ItemParameters] = None
    skill_ids: list[str] = None

    def __post_init__(self):
        if self.skill_ids is None:
            self.skill_ids = []


@dataclass
class MasteryState:
    """Per-learner, per-skill competency estimate."""
    learner_id: str
    skill_id: str
    skill_theta: float
    standard_error: float
    evidence_items: int = 0
    status: str = "unknown"  # unknown, developing, proficient, mastered, at_risk
