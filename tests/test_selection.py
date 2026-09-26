"""Unit tests for adaptive item selection, exposure capping, and content balancing."""
import random
import pytest
from libs.mastery_domain.irt import ItemParameters
from libs.mastery_domain.models import Item
from libs.mastery_domain.selection import select_next_item


def make_item(item_id: str, a: float, b: float, area: str) -> Item:
    return Item(
        item_id=item_id,
        item_code=f"CODE_{item_id}",
        stem=f"Question {item_id}",
        content_area=area,
        parameters=ItemParameters(item_id=item_id, a=a, b=b, c=0.2),
        skill_ids=["PY.VAR"],
    )


def test_select_next_item_excludes_already_administered():
    items = [
        make_item("I1", a=1.5, b=0.0, area="fundamentals"),
        make_item("I2", a=1.2, b=0.0, area="application"),
    ]
    # If I1 is already administered, selection MUST return I2
    selected = select_next_item(
        candidates=items,
        current_theta=0.0,
        already_administered_ids={"I1"},
        exposure_counts={},
    )
    assert selected is not None
    assert selected.item_id == "I2"


def test_select_next_item_enforces_hard_exposure_cap():
    items = [
        make_item("I1", a=2.0, b=0.0, area="fundamentals"),  # Most informative
        make_item("I2", a=1.0, b=0.0, area="fundamentals"),
    ]
    # I1 has reached exposure limit (100)
    selected = select_next_item(
        candidates=items,
        current_theta=0.0,
        already_administered_ids=set(),
        exposure_counts={"I1": 100},
        max_exposure_per_item=100,
    )
    assert selected is not None
    # I1 is disqualified by exposure cap, so I2 must be selected
    assert selected.item_id == "I2"


def test_select_next_item_respects_content_constraint():
    items = [
        make_item("I1", a=2.0, b=0.0, area="fundamentals"),
        make_item("I2", a=1.8, b=0.0, area="synthesis"),
    ]
    # We specifically need a "synthesis" item
    selected = select_next_item(
        candidates=items,
        current_theta=0.0,
        already_administered_ids=set(),
        exposure_counts={},
        needed_content_area="synthesis",
    )
    assert selected is not None
    assert selected.item_id == "I2"
    assert selected.content_area == "synthesis"


def test_select_next_item_top_k_randomization():
    items = [
        make_item(f"I{i}", a=1.0 + i * 0.1, b=0.0, area="application")
        for i in range(10)
    ]
    rng1 = random.Random(42)
    rng2 = random.Random(99)

    s1 = select_next_item(
        candidates=items,
        current_theta=0.0,
        already_administered_ids=set(),
        exposure_counts={},
        top_k=5,
        rng=rng1,
    )
    s2 = select_next_item(
        candidates=items,
        current_theta=0.0,
        already_administered_ids=set(),
        exposure_counts={},
        top_k=5,
        rng=rng2,
    )
    assert s1 is not None and s2 is not None
    # Selected items should come from the top 5
    top_5_ids = {items[i].item_id for i in range(5, 10)}
    assert s1.item_id in top_5_ids
    assert s2.item_id in top_5_ids
