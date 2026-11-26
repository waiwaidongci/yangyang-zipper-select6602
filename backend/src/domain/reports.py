"""Describe the lab's scalar result tables for JSON and approved CSV downloads."""

from .elastic import Fit
from .lineplan import Layout
from .selection import Candidate
from .settings import FIELDS, POINTS

BATCH_LABELS = {"scope": "汇总范围", "line": "装配线", "batch_id": "留出批次", "rows": "试片数",
                "full_mae_n": "全测点 MAE（N）",
                "selected_mae_n": "筛选测点 MAE（N）", "mae_delta_n": "MAE 增量（N）",
                "full_rmse_n": "全测点 RMSE（N）", "selected_rmse_n": "筛选测点 RMSE（N）",
                "rmse_delta_n": "RMSE 增量（N）", "limit_n": "MAE 上限（N）", "within_limit": "是否合格"}


def table(key: str, title: str, labels: dict[str, str], rows: list[dict]) -> dict:
    formatted = [
        {name: round(value, 6) if type(value) is float else value for name, value in row.items()}
        for row in rows
    ]
    return {"key": key, "title": title, "columns": list(labels), "labels": labels, "rows": formatted}


def plan_table(layouts: dict[str, Layout], trimmed: dict[str, Fit], budget: int) -> dict:
    labels = {"line": "装配线", "feature": "测点列名", "point": "测点", "shared": "两线共用",
              "slot": "量具槽位", "cost_seconds": "单片布点秒数", "line_used_seconds": "该线累计用时（秒）",
              "line_budget_seconds": "该线预算（秒）", "selected_coef_n": "筛选后拟合标准化系数（N）"}
    union = sorted({feature for layout in layouts.values() for feature in layout.features})
    slots = {feature: index + 1 for index, feature in enumerate(union)}
    rows = []
    for line in sorted(layouts):
        layout = layouts[line]
        weights = dict(zip(trimmed[line].features, trimmed[line].coefficients))
        used = 0
        for feature in layout.features:
            used += POINTS[feature][1]
            rows.append({"line": line, "feature": feature, "point": FIELDS[feature],
                         "shared": "是" if any(feature in other.features for other in layouts.values()
                                               if other.line != line) else "否",
                         "slot": slots[feature], "cost_seconds": POINTS[feature][1],
                         "line_used_seconds": used, "line_budget_seconds": budget,
                         "selected_coef_n": weights.get(feature)})
    return table("line_point_plan", "两线量具测点方案（同次签核一次性切换）", labels, rows)


def frequency_table(candidates: dict[str, list[Candidate]], layouts: dict[str, Layout],
                    resamples: int) -> dict:
    labels = {"line": "装配线", "rank": "频率排序", "feature": "测点列名", "point": "测点",
              "hits": "入选轮数", "resamples": "重采样总轮数", "frequency": "入选频率",
              "mean_abs_coef_n": "平均标准化绝对系数（N）", "cost_seconds": "单片布点秒数",
              "eligible": "频率达标", "status": "两线布点状态"}
    rows = []
    for line in sorted(candidates):
        chosen = set(layouts[line].features)
        for rank, point in enumerate(candidates[line], 1):
            if point.feature in chosen:
                status = "selected"
            elif not point.eligible:
                status = "below_frequency"
            else:
                status = "not_selected"
            rows.append({"line": line, "rank": rank, "feature": point.feature, "point": FIELDS[point.feature],
                         "hits": point.hits, "resamples": resamples, "frequency": point.frequency,
                         "mean_abs_coef_n": point.mean_abs_coef, "cost_seconds": point.cost,
                         "eligible": "是" if point.eligible else "否", "status": status})
    return table("point_frequency", "两线候选测点入选频率", labels, rows)


def loo_table(layouts: dict[str, Layout]) -> dict:
    labels = {"scope": "汇总范围", "line": "装配线", "batch_id": "留出训练批次", "rows": "试片数",
              "mae_n": "留一 MAE（N）"}
    rows = []
    for line in sorted(layouts):
        layout = layouts[line]
        total = sum(batch["rows"] for batch in layout.loo_batches)
        rows.append({"scope": "overall", "line": line, "batch_id": None, "rows": total,
                     "mae_n": layout.loo_mae_n})
        rows.extend({"scope": "batch", "line": line, **batch} for batch in layout.loo_batches)
    return table("loo_batches", "训练批逐批留一评估", labels, rows)


def validation_tables(summary: list[dict], observed: list[dict]) -> list[dict]:
    labelled = [{**row, "within_limit": "是" if row["within_limit"] else "否"} for row in summary]
    return [table("holdout_batches", "两线独立批次误差对照", BATCH_LABELS, labelled),
            table("holdout_predictions", "两线独立批试片预测核对", {
                "line": "装配线", "id": FIELDS["id"], "batch_id": FIELDS["batch_id"],
                "actual_n": "实测破坏力（N）",
                "full_prediction_n": "全测点估计（N）", "selected_prediction_n": "筛选测点估计（N）",
            }, observed)]


def qualification_table(verdicts: list[dict]) -> dict:
    labels = {"line": "装配线", "holdout_batches": "独立批数", "worst_mae_n": "最差独立批 MAE（N）",
              "limit_n": "MAE 上限（N）", "qualified": "是否合格", "reason": "判定说明"}
    rows = [{**row, "qualified": "是" if row["qualified"] else "否"} for row in verdicts]
    return table("line_qualification", "两线签核门槛判定", labels, rows)


def retest_table(rows: list[dict]) -> dict:
    return table("retest_queue", "两线待检拉片破坏试验顺序", {
        "line": "装配线", "position": "顺序", "id": FIELDS["id"], "batch_id": FIELDS["batch_id"],
        "estimated_force_n": "筛选测点估计（N）", "retest_force_n": "优先复测线（N）", "action": "试验安排",
    }, rows)


def resampling_table(traces: dict[str, list[dict]]) -> dict:
    rows = [{"line": line, **entry} for line in sorted(traces) for entry in traces[line]]
    return table("resample_trace", "两线整批重采样明细", {
        "line": "装配线", "iteration": "轮次", "batch_ids": "入样训练批次",
        "rows": "样本数", "active_points": "非零系数测点",
    }, rows)
