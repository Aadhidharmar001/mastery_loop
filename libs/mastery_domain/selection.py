"""Item Selection Algorithm with Exposure Control & Content Constraints.

Psychometric Principle:
Pure maximum-information selection repeatedly selects the few best questions,
causing question leaks and bank exhaustion. This module balances:
1. Maximum Fisher Information at current theta.
2. Hard exposure cap: items administered too frequently are disqualified.
3. Top-K randomization: pick uniformly among the top-k informative items.
4. Content balancing: prioritize underrepresented content areas.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Set
from libs.mastery_domain.irt import ItemParameters, information
from libs.mastery_domain.models import Item


def select_next_item(
    candidates: List[Item],
    current_theta: float,
    already_administered_ids: Set[str],
    exposure_counts: Dict[str, int],
    max_exposure_per_item: int = 100,
    top_k: int = 5,
    needed_content_area: Optional[str] = None,
    rng: Optional[random.Random] = None,
) -> Optional[Item]:
    """Select the next best item for a learner given their ability estimate.

    Steps:
    1. Filter out already administered items.
    2. Enforce hard exposure cap (exclude items with count >= max_exposure_per_item).
    3. Filter by content area if a specific content area is required.
    4. Rank candidates by Fisher Information at current_theta.
    5. Randomly choose one item from the top-K candidates.
    """
    if rng is None:
        rng = random.Random()

    # Step 1 & 2: Exclude already seen items and items exceeding exposure cap
    eligible: List[Item] = []
    for item in candidates:
        if item.item_id in already_administered_ids:
            continue
        count = exposure_counts.get(item.item_id, 0)
        if count >= max_exposure_per_item:
            continue
        eligible.append(item)

    if not eligible:
        return None

    # Step 3: Apply content constraint if specified and available
    if needed_content_area:
        content_matches = [i for i in eligible if i.content_area == needed_content_area]
        if content_matches:
            eligible = content_matches

    # Step 4: Compute Fisher information for each candidate
    def item_info(item: Item) -> float:
        if not item.parameters:
            return 0.0
        return information(current_theta, item.parameters)

    # Sort descending by Fisher Information
    eligible.sort(key=item_info, reverse=True)

    # Step 5: Top-K randomization
    k = min(top_k, len(eligible))
    top_pool = eligible[:k]

    return rng.choice(top_pool)
