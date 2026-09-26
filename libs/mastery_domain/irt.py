"""Pure Item Response Theory (IRT) Domain Mathematics.

This module implements the 3-Parameter Logistic (3PL) IRT model, Fisher Information,
and Bounded Newton-Raphson Maximum Likelihood Estimation (MLE).

Core Concepts:
- Theta (θ): The latent ability of the learner on a logit scale [-4.0, +4.0].
- Discrimination (a): How steeply the probability of a correct answer changes with ability.
- Difficulty (b): The ability level at which a student has an inflection-point probability.
- Guessing (c): The lower asymptote; the baseline probability of guessing correctly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Boundary constraints on the ability continuum
THETA_MIN = -4.0
THETA_MAX = 4.0


class IRTError(ValueError):
    """Raised when IRT parameters or inputs violate mathematical constraints."""
    pass


@dataclass(frozen=True)
class ItemParameters:
    """Psychometric properties of a 3PL item.

    Parameters:
    - a: item discrimination (slope), must be > 0.
    - b: item difficulty (location), plausibly in [-5.0, 5.0].
    - c: pseudo-guessing parameter (floor), in [0.0, 1.0).
    """
    item_id: str
    a: float
    b: float
    c: float = 0.0

    def __post_init__(self) -> None:
        if self.a <= 0:
            raise IRTError(f"{self.item_id}: discrimination must be positive (got {self.a})")
        if not 0.0 <= self.c < 1.0:
            raise IRTError(f"{self.item_id}: guessing must be in [0, 1) (got {self.c})")
        if not -5.0 <= self.b <= 5.0:
            raise IRTError(f"{self.item_id}: difficulty out of plausible range [-5, 5] (got {self.b})")


@dataclass(frozen=True)
class Response:
    """A learner's binary response to a calibrated item."""
    item: ItemParameters
    correct: bool


@dataclass(frozen=True)
class AbilityEstimate:
    """The outcome of ability estimation (Newton-Raphson MLE)."""
    theta: float
    standard_error: float
    iterations: int
    converged: bool


def probability(theta: float, item: ItemParameters) -> float:
    """Compute 3PL probability of a correct response: P(θ).

    Formula:
        P(θ) = c + (1 - c) / (1 + exp(-a * (θ - b)))

    We guard against float overflow for large values of z = -a * (θ - b).
    """
    z = -item.a * (theta - item.b)

    if z > 700:
        logistic = 0.0
    elif z < -700:
        logistic = 1.0
    else:
        logistic = 1.0 / (1.0 + math.exp(z))

    return item.c + (1.0 - item.c) * logistic


def information(theta: float, item: ItemParameters) -> float:
    """Compute Fisher Information for a 3PL item at a given theta.

    Formula:
        I(θ) = [a² * (P - c)² * (1 - P)] / [(1 - c)² * P]

    Note: When c = 0 (2PL model), this simplifies exactly to:
        I(θ) = a² * P * (1 - P)
    """
    p = probability(theta, item)
    if p <= 0.0 or p >= 1.0:
        return 0.0

    numerator = (item.a ** 2) * ((p - item.c) ** 2) * (1.0 - p)
    denominator = ((1.0 - item.c) ** 2) * p
    return numerator / denominator


def test_information(theta: float, items: list[ItemParameters]) -> float:
    """Compute total Fisher information across an administered test.

    Information is additive: I_total(θ) = sum(I_i(θ)).
    This is the mathematical basis of adaptive testing efficiency.
    """
    return sum(information(theta, i) for i in items)


# Tell pytest that this is a domain function, not a test suite function
test_information.__test__ = False


def standard_error(theta: float, items: list[ItemParameters]) -> float:
    """Compute Standard Error of measurement: SE(θ) = 1 / sqrt(I_total(θ)).

    If test information is zero, standard error is infinite.
    """
    total = test_information(theta, items)
    if total <= 0:
        return float("inf")
    return 1.0 / math.sqrt(total)


def log_likelihood(theta: float, responses: list[Response]) -> float:
    """Compute the log-likelihood of a response pattern given theta."""
    total = 0.0
    for r in responses:
        p = min(max(probability(theta, r.item), 1e-12), 1.0 - 1e-12)
        total += math.log(p) if r.correct else math.log(1.0 - p)
    return total


def _score_and_info(theta: float, responses: list[Response]) -> tuple[float, float]:
    """Compute the score (1st derivative of log-likelihood) and Fisher information at theta."""
    score = 0.0
    info = 0.0
    for r in responses:
        p = min(max(probability(theta, r.item), 1e-12), 1.0 - 1e-12)
        a, c = r.item.a, r.item.c

        # Derivative dP/dtheta for the 3PL logistic model
        dp = a * (p - c) * (1.0 - p) / (1.0 - c)
        observed = 1.0 if r.correct else 0.0

        # Score function contribution: [dP/dθ * (y - P)] / [P * (1 - P)]
        score += dp * (observed - p) / (p * (1.0 - p))
        info += information(theta, r.item)

    return score, info


def all_same_response(responses: list[Response]) -> bool:
    """Check if all responses are either all-correct or all-incorrect."""
    return len({r.correct for r in responses}) == 1


def estimate_ability(
    responses: list[Response],
    initial_theta: float = 0.0,
    max_iterations: int = 40,
    tolerance: float = 1e-4,
) -> AbilityEstimate:
    """Bounded Newton-Raphson Maximum Likelihood Estimation (MLE) of theta.

    Handling edge cases:
    - If empty: raises IRTError.
    - If all correct: no finite MLE exists, pinned to THETA_MAX (+4.0), converged=False.
    - If all incorrect: pinned to THETA_MIN (-4.0), converged=False.
    - Steps are clamped to [-1.0, 1.0] to prevent unstable divergence.
    """
    if not responses:
        raise IRTError("cannot estimate ability without responses")

    if all_same_response(responses):
        theta = THETA_MAX if responses[0].correct else THETA_MIN
        return AbilityEstimate(
            theta=theta,
            standard_error=standard_error(theta, [r.item for r in responses]),
            iterations=0,
            converged=False,
        )

    theta = min(max(initial_theta, THETA_MIN), THETA_MAX)

    for iteration in range(1, max_iterations + 1):
        score, info = _score_and_info(theta, responses)
        if info <= 1e-9:
            break

        step = score / info
        # Damp large steps so a flat likelihood cannot throw the estimate off scale
        step = max(-1.0, min(1.0, step))
        new_theta = min(max(theta + step, THETA_MIN), THETA_MAX)

        if abs(new_theta - theta) < tolerance:
            theta = new_theta
            return AbilityEstimate(
                theta=round(theta, 4),
                standard_error=standard_error(theta, [r.item for r in responses]),
                iterations=iteration,
                converged=True,
            )

        theta = new_theta

    return AbilityEstimate(
        theta=round(theta, 4),
        standard_error=standard_error(theta, [r.item for r in responses]),
        iterations=max_iterations,
        converged=False,
    )


def should_stop(
    responses_count: int,
    current_se: float,
    min_items: int = 8,
    max_items: int = 30,
    target_se: float = 0.30,
) -> tuple[bool, str]:
    """Determine whether an adaptive test session should terminate.

    Rules:
    - Minimum length always wins over precision: tests never stop before min_items.
    - If current_se <= target_se (after min_items), stop with 'target_se_reached'.
    - If responses_count >= max_items, stop with 'max_items'.
    """
    if min_items > max_items:
        raise IRTError("min_items cannot exceed max_items")

    if responses_count < min_items:
        return False, ""

    if current_se <= target_se:
        return True, "target_se_reached"

    if responses_count >= max_items:
        return True, "max_items"

    return False, ""
