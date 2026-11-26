"""Compare frozen per-line models on independent batches and gate the layout switch."""

from collections import defaultdict
from math import fsum, sqrt

from .elastic import Fit
from .settings import TARGET


def _summarize(scope: str, line: str, batch: str | None, rows: list[dict], limit: float) -> dict:
    errors = {}
    for model in ("full", "selected"):
        residuals = [row[f"{model}_prediction_n"] - row["actual_n"] for row in rows]
        errors[f"{model}_mae_n"] = fsum(abs(value) for value in residuals) / len(rows)
        errors[f"{model}_rmse_n"] = sqrt(fsum(value ** 2 for value in residuals) / len(rows))
    return {"scope": scope, "line": line, "batch_id": batch, "rows": len(rows), **errors,
            "mae_delta_n": errors["selected_mae_n"] - errors["full_mae_n"],
            "rmse_delta_n": errors["selected_rmse_n"] - errors["full_rmse_n"],
            "limit_n": limit, "within_limit": errors["selected_mae_n"] <= limit}


def validate_lines(holdout: dict[str, list[dict]], full: dict[str, Fit],
                   trimmed: dict[str, Fit], limit: float) -> tuple[list[dict], list[dict]]:
    summary = []
    observed = []
    for line in sorted(holdout):
        groups = defaultdict(list)
        for row in holdout[line]:
            detail = {"line": line, "id": row["id"], "batch_id": row["batch_id"], "actual_n": row[TARGET],
                      "full_prediction_n": full[line].predict(row),
                      "selected_prediction_n": trimmed[line].predict(row)}
            observed.append(detail)
            groups[detail["batch_id"]].append(detail)
        batches = sorted(groups)
        pooled = [detail for batch in batches for detail in groups[batch]]
        summary.append(_summarize("overall", line, None, pooled, limit))
        summary.extend(_summarize("batch", line, batch, groups[batch], limit) for batch in batches)
    return summary, observed


def qualify_lines(lines: list[str], holdout: dict[str, list[dict]], summary: list[dict]) -> list[dict]:
    """A line qualifies only with its own holdout batches all within the MAE limit."""
    verdicts = []
    for line in lines:
        batches = [row for row in summary if row["line"] == line and row["scope"] == "batch"]
        if not holdout.get(line):
            verdicts.append({"line": line, "holdout_batches": 0, "worst_mae_n": None,
                             "limit_n": None, "qualified": False,
                             "reason": "缺独立批，无法核对误差，继续沿用原方案"})
            continue
        worst = max(batches, key=lambda row: (row["selected_mae_n"], row["batch_id"]))
        passed = all(row["within_limit"] for row in batches)
        verdicts.append({
            "line": line, "holdout_batches": len(batches), "worst_mae_n": worst["selected_mae_n"],
            "limit_n": worst["limit_n"], "qualified": passed,
            "reason": ("合格" if passed else
                       f"独立批 {worst['batch_id']} 筛选 MAE 超上限，继续沿用原方案"),
        })
    return verdicts


def retest_queue(pending: dict[str, list[dict]], trimmed: dict[str, Fit], threshold: float) -> list[dict]:
    result = []
    for line in sorted(pending):
        predictions = [(trimmed[line].predict(row) if trimmed[line].features else None, row)
                       for row in pending[line]]
        predictions.sort(key=lambda pair: (pair[0] if pair[0] is not None else 0, pair[1]["id"]))
        for order, (estimate, row) in enumerate(predictions, 1):
            if estimate is None:
                action = "等待确认测点方案"
            elif estimate < threshold:
                action = "优先做破坏试验"
            else:
                action = "按常规顺序破坏试验"
            result.append({"line": line, "position": order, "id": row["id"], "batch_id": row["batch_id"],
                           "estimated_force_n": estimate, "retest_force_n": threshold, "action": action})
    return result
