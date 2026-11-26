"""Evaluate two-line gauge layouts with leave-one-batch-out and pick the minimax plan."""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

from .elastic import fit
from .selection import Candidate
from .settings import POINTS, TARGET


@dataclass(frozen=True)
class Layout:
    line: str
    features: tuple[str, ...]
    cost_seconds: int
    loo_mae_n: float
    loo_batches: tuple[dict, ...]


def _batches(rows: list[dict]) -> list[list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["batch_id"]].append(row)
    return [grouped[batch] for batch in sorted(grouped)]


def loo_evaluate(train: list[dict], features: tuple[str, ...], options: dict) -> tuple[tuple[dict, ...], float]:
    """Leave one training batch out in turn; score the frozen remainder on it."""
    batches = _batches(train)
    rounds = []
    errors = []
    for index, held in enumerate(batches):
        kept = [row for batch in batches[:index] + batches[index + 1:] for row in batch]
        model = fit(kept, features, options["alpha"], options["l1_ratio"])
        residuals = [abs(model.predict(row) - row[TARGET]) for row in held]
        errors.extend(residuals)
        rounds.append({"batch_id": held[0]["batch_id"], "rows": len(held),
                       "mae_n": fsum(residuals) / len(residuals)})
    return tuple(rounds), fsum(errors) / len(errors)


def _affordable_sequence(candidates: list[Candidate], budget: int) -> list[Candidate]:
    """Pack eligible points in ranked order, skipping any that exceed the remaining seconds."""
    sequence = []
    used = 0
    for candidate in candidates:
        if not candidate.eligible or candidate.cost > budget - used:
            continue
        sequence.append(candidate)
        used += candidate.cost
    return sequence


def plan_layouts(lines: list[str], train: dict[str, list[dict]],
                 candidates: dict[str, list[Candidate]], options: dict) -> dict[str, Layout]:
    """Search ranked prefixes per line; shared points occupy a single gauge slot.

    The chosen layout minimises the worse line's leave-one-batch-out MAE, then the
    summed MAE, slot usage, total seconds and the feature lists for determinism.
    """
    sequences = {line: _affordable_sequence(candidates[line], options["budget_seconds"]) for line in lines}
    cache = {}

    def loo(line: str, features: tuple[str, ...]) -> tuple[tuple[dict, ...], float]:
        if (line, features) not in cache:
            cache[(line, features)] = loo_evaluate(train[line], features, options)
        return cache[(line, features)]

    first, second = lines
    prefixes = {
        line: [tuple(point.feature for point in sequences[line][:count])
               for count in range(len(sequences[line]) + 1)]
        for line in lines
    }
    best_choice = best_key = None
    for features_a in prefixes[first]:
        for features_b in prefixes[second]:
            slots = len(set(features_a) | set(features_b))
            if slots > options["gauge_slots"]:
                continue
            mae_a, mae_b = loo(first, features_a)[1], loo(second, features_b)[1]
            cost = sum(POINTS[feature][1] for feature in (*features_a, *features_b))
            key = (max(mae_a, mae_b), mae_a + mae_b, slots, cost, features_a, features_b)
            if best_key is None or key < best_key:
                best_key, best_choice = key, (features_a, features_b)
    return {
        line: Layout(line, features, sum(POINTS[feature][1] for feature in features),
                     loo(line, features)[1], loo(line, features)[0])
        for line, features in zip(lines, best_choice)
    }
