#!/usr/bin/env python3
# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------

"""Extract and tabulate ProtoP-OD experiment results from run logs.

By default, discovers trials defined in `experiments.yaml` under `--output_root`
(avoiding ad-hoc scratch/debug directories) and reads per-trial `log.txt`,
`config.json`, and `run_failed` markers. Pass `--scan` to inspect arbitrary
run directories outside the YAML grid.

Examples:
    python viz/extract_results.py
    python viz/extract_results.py --preset paper --compare-paper
    python viz/extract_results.py --output_root exps --format latex
    python viz/extract_results.py --output_root exps --tables overview align ablation
    python viz/extract_results.py --output_root exps --format csv -o results.csv
    python viz/extract_results.py --scan --include-incomplete
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# Ensure ProtoP-OD root is importable when invoked as `python viz/extract_results.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from util.experiments import (  # noqa: E402
    DEFAULT_EPOCHS,
    as_float,
    expand_experiments,
    inspect_trial,
    load_experiments_yaml,
    parse_filter_args,
    parse_selector_list,
)


# Metric definitions: key -> (display_label, extractor_fn, precision_digits, color_direction)
# color_direction: +1 higher is better, -1 lower is better, 0 neutral
MetricSpec = Tuple[str, Callable[[Dict[str, Any]], Optional[float]], int, int]


def _get_map(entry: Dict[str, Any]) -> Optional[float]:
    coco = entry.get("test_coco_eval_bbox")
    if isinstance(coco, list) and len(coco) > 0 and coco[0] is not None:
        return float(coco[0]) * 100.0
    return None


def _get_scaled(key: str, scale: float = 1.0) -> Callable[[Dict[str, Any]], Optional[float]]:
    def _extract(entry: Dict[str, Any]) -> Optional[float]:
        val = entry.get(key)
        if val is None:
            return None
        fval = float(val)
        return None if math.isnan(fval) else fval * scale
    return _extract


# NOTE on AE: the Alignment Error is reported as 100 * test_attn_align_error (Eq. 31.4).
# Most AE values in the published chapter (Tables 31.1, 31.2) and preprint (Tables 3-5)
# were reported as 100 * AE**2 due to a bug in the original table script (e.g. Base
# Configuration: published 20.9, actual 45.7). Demonstrator values (Table 31.1 last row,
# preprint Table 2) were not squared. See the "Erratum" section of README.md.
METRICS: Dict[str, MetricSpec] = {
    "mAP": ("mAP", _get_map, 2, 1),
    "PX": ("PX", _get_scaled("test_perplexity", 1.0), 2, -1),
    "AE": ("AE (%)", _get_scaled("test_attn_align_error", 100.0), 2, -1),
    "EE": ("EE (%)", _get_scaled("test_excl_error", 100.0), 2, -1),
    "AAP": ("AAP", _get_scaled("test_active_protos", 1.0), 2, -1),
    "CE Loss": ("CE Loss", _get_scaled("test_loss_ce", 1.0), 3, -1),
    "Bbox Loss": ("Bbox Loss", _get_scaled("test_loss_bbox", 1.0), 3, -1),
    "gIoU Loss": ("gIoU Loss", _get_scaled("test_loss_giou", 1.0), 3, -1),
    "Test Loss": ("Test Loss", _get_scaled("test_loss", 1.0), 3, -1),
    "Train Loss": ("Train Loss", _get_scaled("train_loss", 1.0), 3, -1),
}

OVERVIEW_METRICS = ["mAP", "PX", "AE", "EE", "AAP"]
ALIGN_METRICS = ["mAP", "PX", "AE", "EE"]
HARDMAX_METRICS = ["mAP", "PX", "AE", "EE", "AAP"]
ABLATION_METRICS = ["mAP", "CE Loss", "Bbox Loss", "gIoU Loss"]
LARGE_METRICS = ["mAP", "PX", "AE", "EE", "AAP"]
SUMMARY_METRICS = ["mAP", "PX", "AE", "EE", "AAP"]

ALL_TABLE_NAMES = ("summary", "overview", "align", "hardmax", "ablation", "large")

# Reference paper / preprint values (mean, std_or_None) with corrected AE (100 * AE).
PAPER_REFERENCE: Dict[str, Dict[str, Tuple[float, Optional[float]]]] = {
    "Base Config.": {
        "mAP": (38.0, 0.11), "PX": (71.5, 17.45), "AE": (45.7, 0.43), "EE": (65.6, 3.89),
        "CE Loss": (0.392, 0.000), "Bbox Loss": (0.288, 0.001), "gIoU Loss": (0.663, 0.002),
    },
    "Few Prototypes": {
        "mAP": (37.8, 0.20), "PX": (51.0, 7.21), "AE": (45.5, 0.38), "EE": (63.7, 3.42),
    },
    "Sparsemax": {
        "mAP": (36.7, 0.15), "PX": (33.4, 1.62), "AE": (47.0, 0.36), "EE": (62.7, 0.90), "AAP": (8.47, 0.11),
    },
    "Argmax": {
        "mAP": (33.3, 0.09), "PX": (22.6, 1.42), "AE": (52.9, 0.41), "EE": (0.0, 0.0), "AAP": (1.0, None),
    },
    "Strong Alignment": {
        "mAP": (35.8, 0.11), "PX": (51.0, 14.61), "AE": (38.0, 1.03), "EE": (51.7, 4.10),
    },
    "Demonstrator": {
        "mAP": (40.69, None), "PX": (47.82, None), "AE": (41.28, None), "EE": (59.37, None),
    },
    "Neck Ablation": {
        "mAP": (40.0, 0.18), "CE Loss": (0.378, 0.000), "Bbox Loss": (0.274, 0.000), "gIoU Loss": (0.637, 0.001),
    },
    "Align 0.0": {
        "mAP": (38.3, 0.17), "PX": (168.0, 25.59), "AE": (98.4, 0.31), "EE": (89.0, 1.69),
        "CE Loss": (0.395, 0.002), "Bbox Loss": (0.285, 0.001), "gIoU Loss": (0.657, 0.001),
    },
    "Align 0.1": {
        "mAP": (38.3, 0.05), "PX": (140.0, 21.73), "AE": (67.0, 1.12), "EE": (80.9, 2.53),
    },
    "Align 0.5": {
        "mAP": (37.9, 0.19), "PX": (77.5, 16.46), "AE": (49.3, 0.46), "EE": (67.7, 6.13),
    },
    "Align 2.0": {
        "mAP": (37.5, 0.17), "PX": (49.6, 10.49), "AE": (41.5, 0.29), "EE": (53.0, 10.04),
    },
    "Hardmax 0%": {
        "mAP": (38.0, 0.11), "PX": (80.5, 7.91), "AE": (44.8, 0.54), "EE": (69.2, 1.41),
    },
    "Hardmax 25%": {
        "mAP": (37.1, 0.15), "PX": (69.4, 4.03), "AE": (45.3, 0.82), "EE": (61.2, 1.92),
    },
    "Hardmax 50%": {
        "mAP": (36.1, 0.21), "PX": (54.5, 3.60), "AE": (47.4, 0.20), "EE": (55.6, 1.85),
    },
    "Hardmax 75%": {
        "mAP": (34.3, 0.20), "PX": (74.1, 20.22), "AE": (50.1, 0.35), "EE": (55.2, 2.02),
    },
}


def _read_config_json(trial_dir: Path) -> Optional[Dict[str, Any]]:
    cfg_path = trial_dir / "config.json"
    if not cfg_path.exists():
        return None
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _build_trial_record(
    trial_dir: Path,
    exp_name: str,
    variant: str,
    trial_name: str,
    rel_path: str,
    fallback_config: Optional[Dict[str, Any]],
    target_epoch: Optional[int],
    default_epochs: int,
) -> Dict[str, Any]:
    cfg_json = _read_config_json(trial_dir)
    if cfg_json is not None:
        config = cfg_json
        config_source = "config.json"
    elif fallback_config is not None:
        config = dict(fallback_config)
        config_source = "yaml"
    else:
        config = {}
        config_source = "none"

    expected_epochs = int(config.get("epochs", default_epochs))
    st = inspect_trial(trial_dir, expected_epochs=expected_epochs, target_epoch=target_epoch)

    if st.status == "done":
        extract_status = "done"
        selected_epoch = target_epoch if target_epoch is not None else expected_epochs - 1
    elif st.status == "collapsed":
        extract_status = "collapsed"
        selected_epoch = st.last_epoch
    elif st.status == "running":
        extract_status = "incomplete"
        selected_epoch = st.last_epoch
    elif st.n_logged_epochs == 0 and not (trial_dir / "checkpoint.pth").exists():
        extract_status = "missing"
        selected_epoch = None
    else:
        extract_status = "incomplete"
        selected_epoch = st.last_epoch

    selected_entry = st.entries[selected_epoch] if selected_epoch is not None and selected_epoch in st.entries else {}
    metrics = {
        name: extractor(selected_entry)
        for name, (_, extractor, _, _) in METRICS.items()
    }

    return {
        "exp_name": exp_name,
        "variant": variant,
        "trial_name": trial_name,
        "rel_path": rel_path,
        "status": extract_status,
        "live_running": st.status == "running",
        "config_source": config_source,
        "config": config,
        "expected_epochs": expected_epochs,
        "selected_epoch": selected_epoch,
        "n_logged_epochs": st.n_logged_epochs,
        "missing_intermediate": st.missing_intermediate,
        "bad_lines": st.bad_lines,
        "failure_info": st.failure_info,
        "metrics": metrics,
        "raw_entry": selected_entry,
    }


def load_trials_from_yaml(
    output_root: Path,
    yaml_path: Path,
    preset: Optional[str] = None,
    selectors: Optional[Sequence[str]] = None,
    filters: Optional[Dict[str, str]] = None,
    target_epoch: Optional[int] = None,
    default_epochs: int = DEFAULT_EPOCHS,
) -> List[Dict[str, Any]]:
    spec = load_experiments_yaml(yaml_path)
    planned = expand_experiments(
        spec,
        output_root=output_root,
        preset=preset,
        selectors=selectors,
        filters=filters,
    )
    records: List[Dict[str, Any]] = []
    for t in planned:
        records.append(
            _build_trial_record(
                trial_dir=t.output_dir,
                exp_name=t.exp_name,
                variant=t.variant,
                trial_name=f"trial{t.trial_idx:03}",
                rel_path=t.rel_path,
                fallback_config=t.params,
                target_epoch=target_epoch,
                default_epochs=default_epochs,
            )
        )
    return records


def load_trials_by_scan(
    output_root: Path,
    include_hidden: bool = False,
    exp_filter: Optional[Set[str]] = None,
    target_epoch: Optional[int] = None,
    default_epochs: int = DEFAULT_EPOCHS,
) -> List[Dict[str, Any]]:
    found: Set[Path] = set()
    for marker in ("log.txt", "run_failed", ".lock"):
        for path in output_root.rglob(marker):
            if not path.is_file():
                continue
            trial_dir = path.parent
            rel_parts = trial_dir.relative_to(output_root).parts
            if not include_hidden and any(p.startswith(("_", ".")) for p in rel_parts):
                continue
            found.add(trial_dir)

    records: List[Dict[str, Any]] = []
    for trial_dir in sorted(found):
        rel = trial_dir.relative_to(output_root)
        parts = rel.parts
        if len(parts) == 0:
            exp_name, variant, trial_name = output_root.name, "", output_root.name
        elif len(parts) == 1:
            exp_name, variant, trial_name = parts[0], "", parts[0]
        else:
            exp_name, variant, trial_name = parts[0], "/".join(parts[1:-1]), parts[-1]

        if exp_filter is not None and exp_name not in exp_filter:
            continue

        records.append(
            _build_trial_record(
                trial_dir=trial_dir,
                exp_name=exp_name,
                variant=variant,
                trial_name=trial_name,
                rel_path=str(rel) if parts else ".",
                fallback_config=None,
                target_epoch=target_epoch,
                default_epochs=default_epochs,
            )
        )
    return records


def aggregate_metric(trials: Sequence[Dict[str, Any]], metric_key: str) -> Tuple[Optional[float], Optional[float], int]:
    vals = [
        t["metrics"][metric_key]
        for t in trials
        if t["metrics"].get(metric_key) is not None
    ]
    n = len(vals)
    if n == 0:
        return None, None, 0
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if n >= 2 else None
    return mean_v, std_v, n


def _format_sig(val: float, digits: int) -> str:
    if abs(val) < 1e-9:
        val = 0.0
    return f"{val:.{digits}f}"


def _trim_leading_zero(num_str: str) -> str:
    return num_str[1:] if num_str.startswith("0.") else num_str


def format_cell_markdown(mean_v: Optional[float], std_v: Optional[float], digits: int) -> str:
    if mean_v is None:
        return "—"
    rep = _format_sig(mean_v, digits)
    if std_v is not None:
        rep += f" ± {_format_sig(std_v, digits)}"
    return rep


def format_cell_latex(
    mean_v: Optional[float],
    std_v: Optional[float],
    digits: int,
    col_intensity: int = 0,
) -> str:
    if mean_v is None:
        return "--"
    if abs(mean_v) < 1e-5:
        mean_v = 0.0
    if digits <= 2 and abs(mean_v) >= 10.0:
        num_rep = f"{mean_v:#.3g}".rstrip(".")
    else:
        num_rep = f"{mean_v:.{digits}f}"
    if std_v is not None:
        std_rep = _trim_leading_zero(f"{std_v:.{digits}f}")
        num_rep += f"{{\\footnotesize$\\pm${std_rep}}}"
    if col_intensity == 0:
        return num_rep
    if col_intensity > 0:
        return f"\\colorbox{{green!{abs(col_intensity)}}}{{{num_rep}}}"
    return f"\\colorbox{{red!{abs(col_intensity)}}}{{{num_rep}}}"


def _format_markdown_grid(title: str, headers: Sequence[str], body_rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(h), 2) for h in headers]
    for row in body_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        padded = [
            cells[0].ljust(widths[0]),
            *[c.rjust(widths[i]) for i, c in enumerate(cells[1:], start=1)],
        ]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join(
        ["-" * widths[0]] + ["-" * (widths[i] - 1) + ":" for i in range(1, len(widths))]
    ) + " |"

    lines = [f"### {title}", "", _fmt_row(headers), sep]
    lines.extend(_fmt_row(r) for r in body_rows)
    return "\n".join(lines)


def render_table_markdown(
    title: str,
    metric_keys: Sequence[str],
    columns: Dict[str, List[Dict[str, Any]]],
    show_counts: bool = True,
) -> str:
    col_names = list(columns.keys())
    headers = ["Score"] + [
        f"{name} (n={len(columns[name])})" if show_counts else name
        for name in col_names
    ]
    body_rows: List[List[str]] = []
    for m_key in metric_keys:
        label, _, digits, _ = METRICS[m_key]
        row = [label]
        for name in col_names:
            mean_v, std_v, _ = aggregate_metric(columns[name], m_key)
            row.append(format_cell_markdown(mean_v, std_v, digits))
        body_rows.append(row)
    return _format_markdown_grid(title, headers, body_rows)


def render_table_latex(
    title: str,
    metric_keys: Sequence[str],
    columns: Dict[str, List[Dict[str, Any]]],
    colored_metrics: Sequence[str] = (),
    color_quant_step: int = 5,
    max_color_intensity: int = 35,
) -> str:
    col_names = list(columns.keys())
    colored_set = set(colored_metrics)
    lines = [
        f"% {title}",
        "\\toprule",
        " & ".join(["Score"] + col_names) + r" \\",
        "\\midrule",
    ]
    for m_key in metric_keys:
        label, _, digits, direction = METRICS[m_key]
        stats = [aggregate_metric(columns[name], m_key) for name in col_names]
        valid_means = [m for m, _, _ in stats if m is not None]

        active_dir = direction if m_key in colored_set else 0
        if valid_means and active_dir != 0:
            min_v, max_v = min(valid_means), max(valid_means)
            v_range = max_v - min_v
            v_mid = (max_v + min_v) / 2.0
        else:
            v_range = 0.0
            v_mid = 0.0

        row_cells = [label.replace("%", r"\%")]
        for mean_v, std_v, _ in stats:
            if mean_v is None or active_dir == 0 or v_range == 0.0:
                intensity = 0
            else:
                raw = ((mean_v - v_mid) / v_range) * (2.0 * max_color_intensity) * active_dir
                intensity = int(color_quant_step * round(raw / color_quant_step))
            row_cells.append(format_cell_latex(mean_v, std_v, digits, intensity))
        lines.append(" & ".join(row_cells) + r" \\")
    lines.append("\\bottomrule")
    return "\n".join(lines)


def _match_param(exp_trials: Sequence[Dict[str, Any]], key: str, target: float) -> List[Dict[str, Any]]:
    matched = []
    for t in exp_trials:
        val = as_float(t["config"].get(key))
        if val is not None and math.isclose(val, target, rel_tol=0.0, abs_tol=1e-6):
            matched.append(t)
    return matched


TableDef = Tuple[str, List[str], Dict[str, List[Dict[str, Any]]], Tuple[str, ...]]


def build_table_definitions(trials: Sequence[Dict[str, Any]]) -> Dict[str, TableDef]:
    by_exp: Dict[str, List[Dict[str, Any]]] = {}
    for t in trials:
        by_exp.setdefault(t["exp_name"], []).append(t)

    # 1. Dynamic summary grouped by (exp_name, variant)
    summary_cols: Dict[str, List[Dict[str, Any]]] = {}
    for t in trials:
        label = f"{t['exp_name']}/{t['variant']}" if t["variant"] else t["exp_name"]
        summary_cols.setdefault(label, []).append(t)

    # 2. Overview table (Paper Table 31.1 / Preprint Table 3)
    overview_cols: Dict[str, List[Dict[str, Any]]] = {}
    for label, group in (
        ("Few Prototypes", by_exp.get("few_protos", [])),
        ("Base Config.", by_exp.get("base_config", [])),
        ("Sparsemax", by_exp.get("sparse", [])),
        ("Argmax", _match_param(by_exp.get("hardmax", []), "hardmax_prototypes", 1.0)),
        ("Strong Alignment", _match_param(by_exp.get("align_coef", []), "proto_align_coef", 8.0)),
        ("Neck after Encoder", by_exp.get("neck_after_encoder", [])),
        ("Demonstrator", by_exp.get("large", [])),
    ):
        if group:
            overview_cols[label] = group

    # 3. Alignment strength sweep (Paper Table 31.2 / Preprint Table 4)
    align_cols: Dict[str, List[Dict[str, Any]]] = {}
    align_values = sorted({
        val for t in by_exp.get("align_coef", [])
        if (val := as_float(t["config"].get("proto_align_coef"))) is not None
    })
    for val in align_values:
        align_cols[f"{val:.1f}"] = _match_param(by_exp.get("align_coef", []), "proto_align_coef", val)

    # 4. Argmax quantization frequency sweep (Preprint Table 5)
    hardmax_cols: Dict[str, List[Dict[str, Any]]] = {}
    hardmax_values = sorted({
        val for t in by_exp.get("hardmax", [])
        if (val := as_float(t["config"].get("hardmax_prototypes"))) is not None
    })
    for val in hardmax_values:
        hardmax_cols[f"{int(round(val * 100))}%"] = _match_param(
            by_exp.get("hardmax", []), "hardmax_prototypes", val
        )

    # 5. Ablation study (Paper Table 31.3 order: no neck -> neck only -> neck + alignment)
    ablation_cols: Dict[str, List[Dict[str, Any]]] = {}
    for label, group in (
        ("Neck Ablation", by_exp.get("no_neck", [])),
        ("Alignment Loss Ablation", _match_param(by_exp.get("align_coef", []), "proto_align_coef", 0.0)),
        ("Base Config.", by_exp.get("base_config", [])),
    ):
        if group:
            ablation_cols[label] = group

    # 6. Demonstrator models (Preprint Table 2)
    large_cols: Dict[str, List[Dict[str, Any]]] = {}
    for label, exp_key in (("large", "large"), ("sparse_neck", "sparse")):
        if by_exp.get(exp_key):
            large_cols[label] = by_exp[exp_key]

    return {
        "summary": (
            "All Discovered Runs",
            SUMMARY_METRICS,
            summary_cols,
            ("mAP",),
        ),
        "overview": (
            "Model Variants Overview (Paper Table 31.1 / Preprint Table 3)",
            OVERVIEW_METRICS,
            overview_cols,
            ("mAP", "PX", "AE", "EE"),
        ),
        "align": (
            "Prototype Alignment Strength Sweep (Paper Table 31.2 / Preprint Table 4)",
            ALIGN_METRICS,
            align_cols,
            ("mAP", "PX", "AE", "EE"),
        ),
        "hardmax": (
            "Argmax Quantization Frequency Sweep (Preprint Table 5)",
            HARDMAX_METRICS,
            hardmax_cols,
            ("mAP", "PX", "AE", "EE"),
        ),
        "ablation": (
            "Ablation Study (Paper Table 31.3 / Preprint Table 6)",
            ABLATION_METRICS,
            ablation_cols,
            ("mAP", "CE Loss", "Bbox Loss", "gIoU Loss"),
        ),
        "large": (
            "Demonstrator Models (Preprint Table 2)",
            LARGE_METRICS,
            large_cols,
            ("mAP",),
        ),
    }


def render_paper_comparison_markdown(trials: Sequence[Dict[str, Any]]) -> str:
    """Compare reproduced metrics against published/preprint targets (AE corrected)."""
    by_exp: Dict[str, List[Dict[str, Any]]] = {}
    for t in trials:
        by_exp.setdefault(t["exp_name"], []).append(t)

    groups: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("Base Config.", by_exp.get("base_config", [])),
        ("Few Prototypes", by_exp.get("few_protos", [])),
        ("Sparsemax", by_exp.get("sparse", [])),
        ("Argmax", _match_param(by_exp.get("hardmax", []), "hardmax_prototypes", 1.0)),
        ("Strong Alignment", _match_param(by_exp.get("align_coef", []), "proto_align_coef", 8.0)),
        ("Demonstrator", by_exp.get("large", [])),
        ("Neck Ablation", by_exp.get("no_neck", [])),
        ("Align 0.0", _match_param(by_exp.get("align_coef", []), "proto_align_coef", 0.0)),
        ("Align 0.1", _match_param(by_exp.get("align_coef", []), "proto_align_coef", 0.1)),
        ("Align 0.5", _match_param(by_exp.get("align_coef", []), "proto_align_coef", 0.5)),
        ("Align 2.0", _match_param(by_exp.get("align_coef", []), "proto_align_coef", 2.0)),
        ("Hardmax 0%", _match_param(by_exp.get("hardmax", []), "hardmax_prototypes", 0.0)),
        ("Hardmax 25%", _match_param(by_exp.get("hardmax", []), "hardmax_prototypes", 0.25)),
        ("Hardmax 50%", _match_param(by_exp.get("hardmax", []), "hardmax_prototypes", 0.5)),
        ("Hardmax 75%", _match_param(by_exp.get("hardmax", []), "hardmax_prototypes", 0.75)),
    ]

    headers = ["Configuration", "n", "Metric", "Reproduced", "Paper (AE corr.)", "Δ"]
    rows: List[List[str]] = []
    for name, grp in groups:
        if not grp or name not in PAPER_REFERENCE:
            continue
        ref_map = PAPER_REFERENCE[name]
        first = True
        for m_key, (ref_mean, ref_std) in ref_map.items():
            label, _, digits, _ = METRICS[m_key]
            mean_v, std_v, count = aggregate_metric(grp, m_key)
            if mean_v is None:
                continue
            delta = mean_v - ref_mean
            if abs(delta) < 1e-9:
                delta = 0.0
            rows.append([
                name if first else "",
                str(count) if first else "",
                label,
                format_cell_markdown(mean_v, std_v, digits),
                format_cell_markdown(ref_mean, ref_std, digits),
                f"{delta:+.{digits}f}",
            ])
            first = False

    if not rows:
        return ""
    return _format_markdown_grid(
        "Comparison Against Published / Preprint Reference (AE Corrected)",
        headers,
        rows,
    )


def render_csv(trials: Sequence[Dict[str, Any]]) -> str:
    config_fields = [
        "backbone", "use_neck", "prototype_n", "sparse_neck",
        "hardmax_prototypes", "proto_align_coef", "enc_layers",
        "neck_after_encoder", "bf16", "seed",
    ]
    metric_fields = list(METRICS.keys())
    fieldnames = [
        "exp_name", "variant", "trial_name", "rel_path", "status",
        "epoch", "expected_epochs", "config_source",
        *config_fields,
        *metric_fields,
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for t in trials:
        row: Dict[str, Any] = {
            "exp_name": t["exp_name"],
            "variant": t["variant"],
            "trial_name": t["trial_name"],
            "rel_path": t["rel_path"],
            "status": t["status"],
            "epoch": "" if t["selected_epoch"] is None else t["selected_epoch"],
            "expected_epochs": t["expected_epochs"],
            "config_source": t["config_source"],
        }
        for k in config_fields:
            row[k] = t["config"].get(k, "")
        for m in metric_fields:
            v = t["metrics"].get(m)
            row[m] = "" if v is None else f"{v:.6f}"
        writer.writerow(row)
    return buf.getvalue()


def render_json(
    all_trials: Sequence[Dict[str, Any]],
    active_trials: Sequence[Dict[str, Any]],
    selected_tables: Sequence[str],
    table_defs: Dict[str, TableDef],
) -> str:
    tables_out: Dict[str, Any] = {}
    for t_name in selected_tables:
        title, metric_keys, columns, _ = table_defs[t_name]
        if not columns:
            continue
        col_out: Dict[str, Any] = {}
        for col_label, col_trials in columns.items():
            col_metrics = {}
            for m_key in metric_keys:
                mean_v, std_v, count = aggregate_metric(col_trials, m_key)
                col_metrics[m_key] = {"mean": mean_v, "std": std_v, "n": count}
            col_out[col_label] = {"n_trials": len(col_trials), "metrics": col_metrics}
        tables_out[t_name] = {"title": title, "columns": col_out}

    payload = {
        "counts": {
            "total": len(all_trials),
            "done": sum(1 for t in all_trials if t["status"] == "done"),
            "collapsed": sum(1 for t in all_trials if t["status"] == "collapsed"),
            "incomplete": sum(1 for t in all_trials if t["status"] == "incomplete"),
            "missing": sum(1 for t in all_trials if t["status"] == "missing"),
            "aggregated": len(active_trials),
        },
        "tables": tables_out,
        "trials": [
            {
                "exp_name": t["exp_name"],
                "variant": t["variant"],
                "trial_name": t["trial_name"],
                "rel_path": t["rel_path"],
                "status": t["status"],
                "config_source": t["config_source"],
                "epoch": t["selected_epoch"],
                "expected_epochs": t["expected_epochs"],
                "missing_intermediate": t["missing_intermediate"],
                "failure_info": t["failure_info"],
                "config": t["config"],
                "metrics": t["metrics"],
            }
            for t in all_trials
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


def print_status_report(all_trials: Sequence[Dict[str, Any]], stream=sys.stderr) -> None:
    done = [t for t in all_trials if t["status"] == "done"]
    collapsed = [t for t in all_trials if t["status"] == "collapsed"]
    incomplete = [t for t in all_trials if t["status"] == "incomplete"]
    missing = [t for t in all_trials if t["status"] == "missing"]

    parts = [f"{len(done)} done", f"{len(collapsed)} collapsed", f"{len(incomplete)} incomplete"]
    if missing:
        parts.append(f"{len(missing)} not started")
    print(f"Trials ({len(all_trials)}): " + ", ".join(parts) + ".", file=stream)

    for t in collapsed:
        info = t["failure_info"] or {}
        ep = info.get("epoch", t["selected_epoch"])
        print(f"  [COLLAPSED]  {t['rel_path']} (epoch={ep})", file=stream)
    for t in incomplete:
        tag = "RUNNING   " if t["live_running"] else "INCOMPLETE"
        last_str = f", last={t['selected_epoch']}" if t["selected_epoch"] is not None else ""
        print(
            f"  [{tag}] {t['rel_path']} "
            f"(logged {t['n_logged_epochs']}/{t['expected_epochs']} epochs{last_str})",
            file=stream,
        )
    for t in done:
        if t["missing_intermediate"]:
            print(
                f"  [WARNING]    {t['rel_path']} reached final epoch {t['selected_epoch']} "
                f"but missed {len(t['missing_intermediate'])} intermediate epoch(s)",
                file=stream,
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate ProtoP-OD experiment logs into Markdown, LaTeX, CSV, or JSON."
    )
    parser.add_argument(
        "--output_root", type=Path, default=Path("exps"),
        help="Root directory containing experiment outputs (default: exps).",
    )
    parser.add_argument(
        "-f", "--config", dest="experiments_yaml", type=Path, default=Path("experiments.yaml"),
        help="Experiment YAML defining the grid (default: experiments.yaml).",
    )
    parser.add_argument(
        "--scan", action="store_true",
        help="Scan all run directories under --output_root instead of following experiments.yaml.",
    )
    parser.add_argument(
        "--include-hidden", action="store_true",
        help="With --scan, also include directories whose names start with '_' or '.'.",
    )
    sel_group = parser.add_mutually_exclusive_group()
    sel_group.add_argument(
        "--preset", default=None, type=str,
        help="Select a named preset from experiments.yaml (YAML mode only).",
    )
    sel_group.add_argument(
        "--exp", nargs="+", default=None,
        help="Filter to specific experiment selector(s) (e.g. `base_config` or `align_coef:proto_align_coef=8.0`).",
    )
    parser.add_argument(
        "--filter", dest="filters", nargs="+", default=None,
        help="Filter YAML-mode trials by parameter value(s), e.g. `--filter bf16=True`.",
    )
    parser.add_argument(
        "--tables", nargs="+", choices=ALL_TABLE_NAMES, default=None,
        help="Tables to render for markdown/latex/json (default: all tables with data).",
    )
    parser.add_argument(
        "--compare-paper", action="store_true",
        help="Append a Markdown table comparing reproduced results against paper/preprint targets.",
    )
    parser.add_argument(
        "--format", choices=("markdown", "latex", "csv", "json"), default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--epoch", type=int, default=None,
        help="Extract a specific 0-indexed epoch instead of each trial's final epoch.",
    )
    parser.add_argument(
        "--default_epochs", type=int, default=DEFAULT_EPOCHS,
        help=f"Fallback total epochs if absent from config (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--include-incomplete", action="store_true",
        help="Include incomplete runs (using their latest logged epoch) in aggregations.",
    )
    parser.add_argument(
        "--include-collapsed", action="store_true",
        help="Include collapsed (run_failed) runs in aggregations.",
    )
    parser.add_argument(
        "-o", "--out", type=Path, default=None,
        help="Write output to file instead of stdout.",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress status summary on stderr.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.output_root.exists():
        print(f"Error: output root does not exist: {args.output_root}", file=sys.stderr)
        return 1

    if args.scan:
        if args.preset is not None or args.filters is not None:
            print("Error: --preset and --filter require YAML mode (omit --scan).", file=sys.stderr)
            return 2
        exp_filter = None
        if args.exp is not None:
            exp_filter = {
                part.strip()
                for raw in args.exp
                for part in raw.split(",")
                if part.strip()
            }
        all_trials = load_trials_by_scan(
            args.output_root,
            include_hidden=args.include_hidden,
            exp_filter=exp_filter,
            target_epoch=args.epoch,
            default_epochs=args.default_epochs,
        )
    else:
        if not args.experiments_yaml.exists():
            print(
                f"Error: experiments YAML not found: {args.experiments_yaml} "
                f"(pass -f <path> or use --scan).",
                file=sys.stderr,
            )
            return 1
        all_trials = load_trials_from_yaml(
            args.output_root,
            yaml_path=args.experiments_yaml,
            preset=args.preset,
            selectors=parse_selector_list(args.exp),
            filters=parse_filter_args(args.filters),
            target_epoch=args.epoch,
            default_epochs=args.default_epochs,
        )

    if not args.quiet:
        print_status_report(all_trials, stream=sys.stderr)

    if not all_trials:
        print("No trials found.", file=sys.stderr)
        return 1

    allowed_statuses = {"done"}
    if args.include_incomplete:
        allowed_statuses.add("incomplete")
    if args.include_collapsed:
        allowed_statuses.add("collapsed")
    active_trials = [t for t in all_trials if t["status"] in allowed_statuses]

    table_defs = build_table_definitions(active_trials)
    if args.tables is not None:
        selected_tables = list(args.tables)
    else:
        selected_tables = [name for name in ALL_TABLE_NAMES if table_defs[name][2]]

    if args.format == "csv":
        output = render_csv(active_trials)
    elif args.format == "json":
        output = render_json(all_trials, active_trials, selected_tables, table_defs)
    else:
        blocks: List[str] = []
        for t_name in selected_tables:
            title, metric_keys, columns, colored_metrics = table_defs[t_name]
            if not columns:
                if args.tables is not None and not args.quiet:
                    print(f"Skipping table '{t_name}': no matching trials.", file=sys.stderr)
                continue
            if args.format == "markdown":
                blocks.append(render_table_markdown(title, metric_keys, columns))
            else:
                blocks.append(
                    render_table_latex(title, metric_keys, columns, colored_metrics=colored_metrics)
                )
        if args.compare_paper and args.format == "markdown":
            cmp_block = render_paper_comparison_markdown(active_trials)
            if cmp_block:
                blocks.append(cmp_block)
        output = ("\n\n".join(blocks) + "\n") if blocks else ""

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    elif output:
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
