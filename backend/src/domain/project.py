"""Entry points for dataset import, seeding and background execution."""

from collections import defaultdict

from .elastic import fit
from .evaluation import qualify_lines, retest_queue, validate_lines
from .fixtures import demo_rows
from .lineplan import plan_layouts
from .records import normalize_rows
from .reports import (frequency_table, loo_table, plan_table, qualification_table,
                      resampling_table, retest_table, validation_tables)
from .selection import resample_candidates
from .settings import FEATURES, SPEC, parse_settings

__all__ = ["SPEC", "demo_rows", "normalize_rows", "analyze"]


def _cohorts(rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    grouped = {"train": defaultdict(list), "holdout": defaultdict(list), "pending": defaultdict(list)}
    for row in sorted(rows, key=lambda row: (row["line"], row["batch_id"], row["id"])):
        grouped[row["split"]][row["line"]].append(row)
    return grouped


def analyze(rows: list[dict], settings: dict) -> dict:
    options = parse_settings(settings)
    cohorts = _cohorts(normalize_rows(rows))
    lines = sorted({line for split in cohorts.values() for line in split})
    train, holdout, pending = (cohorts[split] for split in ("train", "holdout", "pending"))

    candidates, traces = {}, {}
    for line in lines:
        candidates[line], traces[line] = resample_candidates(train[line], options)
    layouts = plan_layouts(lines, train, candidates, options)
    full = {line: fit(train[line], FEATURES, options["alpha"], options["l1_ratio"]) for line in lines}
    trimmed = {
        line: fit(train[line], layouts[line].features, options["alpha"], options["l1_ratio"])
        for line in lines
    }
    summary, observed = validate_lines(holdout, full, trimmed, options["holdout_mae_limit_n"])
    verdicts = qualify_lines(lines, holdout, summary)
    qualified = all(row["qualified"] for row in verdicts)
    queue = retest_queue(pending, trimmed, options["retest_force_n"])

    union = sorted({feature for layout in layouts.values() for feature in layout.features})
    overall = {row["line"]: row for row in summary if row["scope"] == "overall"}
    warnings = []
    for line in lines:
        if not layouts[line].features:
            warnings.append(f"装配线 {line} 在当前频率和布点预算下没有入选测点，对照与待检估计使用训练均值。")
        if line in overall and overall[line]["mae_delta_n"] > 0.5:
            warnings.append(f"装配线 {line} 筛选模型的独立批汇总 MAE 比全测点高逾 0.5 N，请复核省时与误差的取舍。")
    if not qualified:
        failed = "、".join(row["line"] for row in verdicts if not row["qualified"])
        warnings.append(f"装配线 {failed} 未通过独立批门槛，两线继续沿用原测点方案，本次不可签核切换。")
    if not queue:
        warnings.append("本次台账未含待检试片，待检清单为空。")

    layout_text = "；".join(
        f"{line} 线 {len(layouts[line].features)} 点 {layouts[line].cost_seconds}/{options['budget_seconds']} 秒"
        for line in lines
    )
    holdout_text = "；".join(
        f"{line} 线独立批筛选 MAE {round(overall[line]['selected_mae_n'], 6)} N"
        for line in lines if line in overall
    )
    verdict_text = ("两线独立批均合格，可一次签核切换。" if qualified
                    else "两线未全部合格，继续沿用原测点方案。")
    return {
        "summary": (f"两条装配线共用一副量具，按训练批逐批留一评估完成 {options['resamples']} 轮重采样。"
                    f"量具占用 {len(union)}/{options['gauge_slots']} 个槽位（共用点只占一位）：{layout_text}。"
                    f"{holdout_text}。{verdict_text}"),
        "metrics": {"量具已用槽位": len(union), "量具槽位上限": options["gauge_slots"],
                    **{f"{line} 线入选测点数": len(layouts[line].features) for line in lines},
                    **{f"{line} 线布点秒数": layouts[line].cost_seconds for line in lines},
                    **{f"{line} 线留一 MAE（N）": round(layouts[line].loo_mae_n, 6) for line in lines},
                    **{f"{line} 线独立批筛选 MAE（N）": round(overall[line]["selected_mae_n"], 6)
                       for line in lines if line in overall},
                    "独立批 MAE 上限（N）": options["holdout_mae_limit_n"],
                    "两线合格可切换": "是" if qualified else "否",
                    "优先做破坏试验件数": sum(row["action"] == "优先做破坏试验" for row in queue)},
        "qualified": qualified,
        "tables": [plan_table(layouts, trimmed, options["budget_seconds"]),
                   frequency_table(candidates, layouts, options["resamples"]),
                   loo_table(layouts),
                   *validation_tables(summary, observed),
                   qualification_table(verdicts),
                   retest_table(queue),
                   resampling_table(traces)],
        "warnings": warnings,
    }
