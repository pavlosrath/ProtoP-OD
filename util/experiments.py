# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------

"""Shared experiment grid expansion, trial status inspection, and lockfile helpers.

Kept free of PyTorch imports so both `experiment.py` and `viz/extract_results.py`
can import it cheaply without initializing CUDA.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import product as product_iter
import json
import math
import os
from pathlib import Path
import socket
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml


DEFAULT_EPOCHS = 50
LOCK_FILENAME = ".lock"


def trial_seed(idx: int) -> int:
    return 42 + 13 * idx


def parse_scalar(raw: str) -> Any:
    """Safely parse a string scalar into bool, int, float, or str (no eval)."""
    s = raw.strip()
    if s in ("True", "true"):
        return True
    if s in ("False", "false"):
        return False
    if s in ("None", "none", "null"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def as_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def values_match(actual: Any, expected: Any) -> bool:
    """Compare config parameter values tolerating int/float/numeric-string differences."""
    exp_val = parse_scalar(expected) if isinstance(expected, str) else expected
    if type(actual) is bool or type(exp_val) is bool:
        return bool(actual) is bool(exp_val)
    fa, fb = as_float(actual), as_float(exp_val)
    if fa is not None and fb is not None:
        return math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-9)
    return str(actual).strip() == str(exp_val).strip()


def load_experiments_yaml(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "experiments" not in data:
        raise ValueError(f"{path} must be a YAML mapping containing an 'experiments' section.")
    return data


def parse_selector(raw: str) -> Tuple[str, Dict[str, str]]:
    """Parse an experiment selector like `'base_config'` or `'align_coef:proto_align_coef=8.0'`."""
    token = raw.strip()
    if not token:
        raise ValueError("Empty experiment selector.")
    if ":" not in token:
        return token, {}
    exp_name, cond_str = token.split(":", 1)
    exp_name = exp_name.strip()
    if not exp_name:
        raise ValueError(f"Missing experiment name in selector: {raw!r}")
    conds: Dict[str, str] = {}
    for item in cond_str.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected key=value in selector {raw!r}, got {item!r}")
        k, v = item.split("=", 1)
        conds[k.strip()] = v.strip()
    return exp_name, conds


def parse_filter_args(raw_filters: Optional[Sequence[str]]) -> Dict[str, str]:
    """Parse `--filter key=val ...` into a dict."""
    result: Dict[str, str] = {}
    if not raw_filters:
        return result
    for raw in raw_filters:
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Expected key=value in --filter, got {item!r}")
            k, v = item.split("=", 1)
            result[k.strip()] = v.strip()
    return result


def parse_selector_list(raw_items: Optional[Sequence[str]]) -> Optional[List[str]]:
    """Normalize space- and/or comma-separated selector strings without splitting `k1=v1,k2=v2`."""
    if not raw_items:
        return None
    out: List[str] = []
    for raw in raw_items:
        raw = raw.strip()
        if not raw:
            continue
        if ":" in raw:
            # Keep `exp:k1=v1,k2=v2` intact as a single selector
            out.append(raw)
        else:
            for part in raw.split(","):
                part = part.strip()
                if part:
                    out.append(part)
    return out or None


def static_config(exp_config: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in exp_config.items() if not (isinstance(v, list) and len(v) > 0)}


def expand_sweep(exp_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cartesian product of non-empty list-valued keys (keys sorted for deterministic paths)."""
    dyn_keys = sorted(k for k, v in exp_config.items() if isinstance(v, list) and len(v) > 0)
    if not dyn_keys:
        return [{}]
    return [
        dict(zip(dyn_keys, combo))
        for combo in product_iter(*(exp_config[k] for k in dyn_keys))
    ]


@dataclass
class TrialSpec:
    exp_name: str
    variant: str
    trial_idx: int
    seed: int
    output_dir: Path
    rel_path: str
    params: Dict[str, Any]


def expand_experiments(
    spec: Dict[str, Any],
    output_root: Path = Path("exps"),
    preset: Optional[str] = None,
    selectors: Optional[Sequence[str]] = None,
    filters: Optional[Dict[str, str]] = None,
    trial_n_override: Optional[int] = None,
) -> List[TrialSpec]:
    """Expand `experiments.yaml` into a deduplicated list of `TrialSpec` entries."""
    if preset is not None and selectors is not None:
        raise ValueError("Pass either --preset or --exp, not both.")

    all_exps: Dict[str, Any] = spec.get("experiments") or {}
    presets: Dict[str, Any] = spec.get("presets") or {}
    global_cfg: Dict[str, Any] = dict(spec.get("global_config") or {})

    preset_trial_n: Optional[int] = None
    parsed_selectors: List[Tuple[str, Dict[str, str]]] = []

    if preset is not None:
        if preset not in presets:
            raise ValueError(
                f"Unknown preset {preset!r}. Available: {list(presets.keys())}"
            )
        preset_entry = presets[preset] or {}
        preset_select = preset_entry.get("select") or []
        preset_trial_n = preset_entry.get("trial_n")
        for item in preset_select:
            parsed_selectors.append(parse_selector(str(item)))
    elif selectors is not None:
        for item in selectors:
            parsed_selectors.append(parse_selector(str(item)))
    else:
        for exp_name, exp_vals in all_exps.items():
            if not (exp_vals or {}).get("skip", False):
                parsed_selectors.append((exp_name, {}))

    unknown = [name for name, _ in parsed_selectors if name not in all_exps]
    if unknown:
        raise ValueError(
            f"Unknown experiment(s): {unknown}. Available: {list(all_exps.keys())}"
        )

    effective_filters = dict(filters or {})
    base_root = Path(output_root)

    trials: List[TrialSpec] = []
    seen_dirs: set[Path] = set()

    for exp_name, sel_conds in parsed_selectors:
        exp_vals = all_exps[exp_name] or {}
        exp_config = exp_vals.get("config") or {}
        base_trial_n = int(exp_vals.get("trial_n", 1))
        if trial_n_override is not None:
            if trial_n_override < 0:
                raise ValueError(f"--trials must be non-negative, got {trial_n_override}")
            trial_n = trial_n_override
        elif preset_trial_n is not None:
            trial_n = min(base_trial_n, int(preset_trial_n))
        else:
            trial_n = base_trial_n

        combined_conds = {**sel_conds, **effective_filters}

        exp_static = {**global_cfg, **static_config(exp_config)}
        for dyn_cfg in expand_sweep(exp_config):
            cfg = {**exp_static, **dyn_cfg}
            if combined_conds and not all(
                k in cfg and values_match(cfg[k], v) for k, v in combined_conds.items()
            ):
                continue

            variant_parts = [f"{k}_{v}" for k, v in dyn_cfg.items()]
            variant = "/".join(variant_parts)
            config_rel = Path(exp_name, *variant_parts)

            for trial_i in range(trial_n):
                trial_rel = config_rel / f"trial{trial_i:03}"
                trial_dir = base_root / trial_rel
                if trial_dir in seen_dirs:
                    continue
                seen_dirs.add(trial_dir)

                seed = trial_seed(trial_i)
                trial_params = {
                    **cfg,
                    "output_dir": str(trial_dir),
                    "resume": str(trial_dir / "checkpoint.pth"),
                    "seed": seed,
                }
                trials.append(
                    TrialSpec(
                        exp_name=exp_name,
                        variant=variant,
                        trial_idx=trial_i,
                        seed=seed,
                        output_dir=trial_dir,
                        rel_path=str(trial_rel),
                        params=trial_params,
                    )
                )

    return trials


# ---------------------------------------------------------------------------
# Log / failure / lockfile / status inspection
# ---------------------------------------------------------------------------


def read_log_entries(log_path: Path) -> Tuple[Dict[int, Dict[str, Any]], int]:
    """Read `log.txt` JSONL into `{epoch: entry}` (keeping latest entry per epoch)."""
    entries: Dict[int, Dict[str, Any]] = {}
    bad_lines = 0
    if not log_path.exists():
        return entries, bad_lines
    try:
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    bad_lines += 1
                    continue
                if not isinstance(entry, dict) or "epoch" not in entry:
                    continue
                try:
                    ep = int(entry["epoch"])
                except (TypeError, ValueError):
                    bad_lines += 1
                    continue
                entries[ep] = entry
    except OSError:
        pass
    return entries, bad_lines


def read_failure_info(failed_path: Path) -> Optional[Dict[str, Any]]:
    if not failed_path.exists():
        return None
    try:
        text = failed_path.read_text(encoding="utf-8").strip()
    except OSError:
        return {}
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"message": text}
    except json.JSONDecodeError:
        return {"message": text}


def read_trial_lock(trial_dir: Path) -> Optional[Dict[str, Any]]:
    lock_path = trial_dir / LOCK_FILENAME
    if not lock_path.exists():
        return None
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {"_mtime": lock_path.stat().st_mtime}
        data = json.loads(raw)
        if isinstance(data, dict):
            data["_mtime"] = lock_path.stat().st_mtime
            return data
        return {"_mtime": lock_path.stat().st_mtime}
    except (OSError, json.JSONDecodeError):
        return None


def is_lock_alive(lock_info: Optional[Dict[str, Any]]) -> bool:
    """Return True if a lock appears to belong to a live process."""
    if lock_info is None:
        return False
    host = lock_info.get("host")
    pid = lock_info.get("pid")
    if host is None or pid is None:
        # Newly created lock still being written? Give a 5s grace window.
        mtime = lock_info.get("_mtime", 0.0)
        return (time.time() - mtime) < 5.0
    if host != socket.gethostname():
        # Cannot probe a remote host's PID locally; treat remote lock as active.
        return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (ValueError, OSError):
        return False


def acquire_trial_lock(trial_dir: Path, gpu_idx: int) -> Optional[Path]:
    """Atomically claim `trial_dir/.lock`. Returns the lock Path on success, else None."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    lock_path = trial_dir / LOCK_FILENAME
    payload = json.dumps(
        {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "gpu": gpu_idx,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        indent=2,
    ) + "\n"

    for attempt in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if attempt == 0:
                existing = read_trial_lock(trial_dir)
                if existing is not None and not is_lock_alive(existing):
                    try:
                        lock_path.unlink()
                    except OSError:
                        return None
                    continue
            return None
        try:
            os.write(fd, payload.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return lock_path
    return None


def release_trial_lock(lock_path: Optional[Path]) -> None:
    """Release `lock_path` only if it still belongs to the current host & PID."""
    if lock_path is None or not lock_path.exists():
        return
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if data.get("host") == socket.gethostname() and data.get("pid") == os.getpid():
        try:
            lock_path.unlink()
        except OSError:
            pass


@dataclass
class TrialStatus:
    status: str  # 'done', 'collapsed', 'running', 'resume', 'new'
    last_epoch: Optional[int]
    n_logged_epochs: int
    expected_epochs: int
    missing_intermediate: List[int] = field(default_factory=list)
    bad_lines: int = 0
    failure_info: Optional[Dict[str, Any]] = None
    lock_info: Optional[Dict[str, Any]] = None
    entries: Dict[int, Dict[str, Any]] = field(default_factory=dict)


def inspect_trial(
    trial_dir: Path,
    expected_epochs: int = DEFAULT_EPOCHS,
    continue_if_failed: bool = False,
    target_epoch: Optional[int] = None,
) -> TrialStatus:
    """Inspect a trial directory without loading checkpoints."""
    entries, bad_lines = read_log_entries(trial_dir / "log.txt")
    failure_info = read_failure_info(trial_dir / "run_failed")
    lock_info = read_trial_lock(trial_dir)
    lock_alive = is_lock_alive(lock_info)

    logged_epochs = sorted(entries.keys())
    last_epoch = logged_epochs[-1] if logged_epochs else None
    final_epoch = target_epoch if target_epoch is not None else expected_epochs - 1

    missing_intermediate: List[int] = []
    if not continue_if_failed and failure_info is not None:
        status = "collapsed"
    elif final_epoch in entries:
        status = "done"
        missing_intermediate = [ep for ep in range(final_epoch) if ep not in entries]
    elif lock_alive:
        status = "running"
    elif (trial_dir / "checkpoint.pth").exists():
        status = "resume"
    else:
        status = "new"

    return TrialStatus(
        status=status,
        last_epoch=last_epoch,
        n_logged_epochs=len(logged_epochs),
        expected_epochs=expected_epochs,
        missing_intermediate=missing_intermediate,
        bad_lines=bad_lines,
        failure_info=failure_info,
        lock_info=lock_info if lock_alive else None,
        entries=entries,
    )


# ---------------------------------------------------------------------------
# Parameter validation & CLI serialization for main.py
# ---------------------------------------------------------------------------


def params_to_cli_args(
    params: Dict[str, Any],
    parser: argparse.ArgumentParser,
    always_include: Iterable[str] = ("output_dir", "resume", "seed"),
) -> List[str]:
    """Validate `params` against `parser` and convert into a `main.py` CLI argv list."""
    actions_by_dest: Dict[str, argparse.Action] = {}
    for action in parser._actions:
        if action.dest == "help":
            continue
        actions_by_dest[action.dest] = action

    unknown = [k for k in params if k not in actions_by_dest]
    if unknown:
        raise ValueError(f"Unknown parameter(s) in experiment config: {unknown}. Typo?")

    always_set = set(always_include)
    argv: List[str] = []

    for dest, action in actions_by_dest.items():
        if dest not in params:
            continue
        val = params[dest]
        if val is None:
            continue
        opt = action.option_strings[-1] if action.option_strings else None
        if opt is None:
            continue

        if isinstance(action, argparse._StoreTrueAction):
            if not isinstance(val, bool):
                raise ValueError(f"Parameter '{dest}' expects a boolean, got {val!r}")
            if val:
                argv.append(opt)
        elif isinstance(action, argparse._StoreFalseAction):
            if not isinstance(val, bool):
                raise ValueError(f"Parameter '{dest}' expects a boolean, got {val!r}")
            if not val:
                argv.append(opt)
        elif action.nargs in ("+", "*"):
            if not isinstance(val, (list, tuple)):
                val = [val]
            if list(val) != list(action.default or []) or dest in always_set:
                argv.append(opt)
                argv.extend(str(item) for item in val)
        else:
            if dest in always_set or not values_match(val, action.default):
                argv.extend([opt, str(val)])

    return argv
