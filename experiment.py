#!/usr/bin/env python3
# ------------------------------------------------------------------------
# ProtoP-OD
# ------------------------------------------------------------------------

"""Conduct parallel ProtoP-OD experiments across GPUs.

Runs each trial in an isolated `main.py` subprocess pinned to a single physical
GPU via `CUDA_VISIBLE_DEVICES`, logging stdout/stderr to `<trial_dir>/stdout.log`
and coordinating concurrent runners via atomic `<trial_dir>/.lock` files.

Examples:
    python experiment.py --dry_run
    python experiment.py --preset quick --dry_run
    python experiment.py 0,1,2,3 --preset paper
    python experiment.py 0,1 --exp base_config align_coef:proto_align_coef=8.0 --trials 1
    python experiment.py 2 --preset paper            # join a running sweep on a newly freed GPU
    python experiment.py --preset paper --print-cmds # emit standalone main.py commands (e.g. Slurm)
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Deque, Dict, IO, List, Optional, Sequence, Tuple

from util.experiments import (
    DEFAULT_EPOCHS,
    TrialSpec,
    TrialStatus,
    acquire_trial_lock,
    expand_experiments,
    inspect_trial,
    load_experiments_yaml,
    params_to_cli_args,
    parse_filter_args,
    parse_selector_list,
    release_trial_lock,
)


IDLE_GPU_MAX_MEM_MIB = 500
MAIN_SCRIPT = Path(__file__).resolve().parent / "main.py"
POLL_INTERVAL_SEC = 0.5
ERROR_TAIL_LINES = 12


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _fmt_duration(seconds: float) -> str:
    secs = int(max(0, seconds))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _list_gpus() -> List[Tuple[int, str, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,gpu_uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if not out:
        return []
    gpus = []
    for line in out.splitlines():
        gpu_id, gpu_uuid, mem_mib = [part.strip() for part in line.split(",")]
        gpus.append((int(gpu_id), gpu_uuid, int(mem_mib)))
    return gpus


def _env_visible_gpu_ids(gpu_info: Sequence[Tuple[int, str, int]]) -> Optional[List[int]]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or not raw.strip():
        return None
    uuid_to_id = {uuid: gid for gid, uuid, _ in gpu_info}
    ids = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        ids.append(uuid_to_id[token] if token in uuid_to_id else int(token))
    return ids


def obtain_idle_gpus(
    max_mem_mib: int = IDLE_GPU_MAX_MEM_MIB,
    allowed_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    gpu_info = _list_gpus()
    proc_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    busy_uuids = {line.strip() for line in proc_out.splitlines() if line.strip()}
    allowed_set = set(allowed_ids) if allowed_ids is not None else None
    return sorted(
        gpu_id
        for gpu_id, gpu_uuid, mem_mib in gpu_info
        if gpu_uuid not in busy_uuids
        and mem_mib <= max_mem_mib
        and (allowed_set is None or gpu_id in allowed_set)
    )


def parse_device_list(lst_str: str) -> List[int]:
    if not isinstance(lst_str, str) or not lst_str.strip():
        raise ValueError("Device list must be a non-empty comma-separated list of GPU indices.")
    parts = [part.strip() for part in lst_str.split(",")]
    if any(p == "" for p in parts):
        raise ValueError(f"Malformed device list: {lst_str!r}")
    result = [int(p) for p in parts]
    if any(idx < 0 for idx in result):
        raise ValueError(f"Negative device IDs are invalid: {result}")
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate device IDs are invalid: {result}")
    return sorted(result)


def parse_shard(raw: str) -> Tuple[int, int]:
    """Parse `'K/N'` (1-indexed shard K of N)."""
    if "/" not in raw:
        raise argparse.ArgumentTypeError(f"Expected K/N (e.g. 1/2), got {raw!r}")
    k_str, n_str = raw.split("/", 1)
    try:
        k, n = int(k_str), int(n_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer K/N, got {raw!r}") from exc
    if n < 1 or not (1 <= k <= n):
        raise argparse.ArgumentTypeError(f"Invalid shard {k}/{n}: need 1 <= K <= N")
    return k, n


def order_trials(
    classified: List[Tuple[TrialSpec, TrialStatus]],
    mode: str,
) -> List[Tuple[TrialSpec, TrialStatus]]:
    if mode == "yaml":
        return list(classified)
    if mode == "resume-first":
        return sorted(
            classified,
            key=lambda pair: 0 if pair[1].status == "resume" else 1,
        )
    if mode == "seed-interleaved":
        return sorted(
            classified,
            key=lambda pair: (0 if pair[1].status == "resume" else 1, pair[0].trial_idx),
        )
    raise ValueError(f"Unknown order mode: {mode!r}")


def _tail_lines(path: Path, n: int = ERROR_TAIL_LINES) -> List[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:]
    except OSError:
        return []


def _last_map_str(status: TrialStatus) -> str:
    if status.last_epoch is None:
        return ""
    entry = status.entries.get(status.last_epoch, {})
    coco = entry.get("test_coco_eval_bbox")
    if isinstance(coco, list) and coco and coco[0] is not None:
        return f", mAP={float(coco[0]) * 100.0:.2f}"
    return ""


@dataclass
class RunningSlot:
    trial: TrialSpec
    gpu_idx: int
    proc: subprocess.Popen
    log_path: Path
    log_file: IO[str]
    lock_path: Path
    start_time: float


def _build_main_argv(
    trial: TrialSpec,
    main_parser: argparse.ArgumentParser,
    log_freq: int,
    for_display: bool = False,
) -> List[str]:
    params = dict(trial.params)
    params["device"] = "cuda:0"
    params["log_freq"] = log_freq
    cli = params_to_cli_args(
        params,
        main_parser,
        always_include=("output_dir", "resume", "seed", "log_freq"),
    )
    py = "python" if for_display else sys.executable
    script = "main.py" if for_display else str(MAIN_SCRIPT)
    return [py, script, *cli]


def _resolve_gpus(requested: Optional[List[int]], max_needed: int) -> List[int]:
    gpu_info = _list_gpus()
    all_gpu_ids = {gid for gid, _, _ in gpu_info}
    env_gpus = _env_visible_gpu_ids(gpu_info)

    if requested is None:
        devices = obtain_idle_gpus(allowed_ids=env_gpus)
        if not devices:
            raise RuntimeError("No idle GPUs found.")
    else:
        invalid = [d for d in requested if d not in all_gpu_ids]
        if invalid:
            raise ValueError(f"Invalid CUDA device IDs {invalid}; available GPUs: {sorted(all_gpu_ids)}")
        if env_gpus is not None and set(requested) != set(env_gpus):
            print(
                f"Note: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} is set, "
                f"but explicit physical GPU IDs {requested} were passed; "
                f"each trial subprocess will pin CUDA_VISIBLE_DEVICES to its assigned physical GPU."
            )
        devices = requested
    return devices[:max_needed]


def _run_coordinator(
    to_run: List[TrialSpec],
    active_devices: List[int],
    main_parser: argparse.ArgumentParser,
    log_freq: int,
    fail_fast: bool,
) -> Tuple[List[Tuple[str, int, str, Optional[str]]], bool]:
    """Run `to_run` across `active_devices` with one isolated subprocess per trial."""
    pending: Deque[TrialSpec] = deque(to_run)
    slots: Dict[int, RunningSlot] = {}
    results: List[Tuple[str, int, str, Optional[str]]] = []

    stop_state = {"draining": False, "abort": False}

    def _on_signal(signum, _frame):
        sig_name = signal.Signals(signum).name
        if not stop_state["draining"]:
            stop_state["draining"] = True
            print(
                f"\n[{_now()}] Received {sig_name}: draining — no new trials will start, "
                f"sending SIGUSR1 to {len(slots)} active trial(s) to stop cleanly at the next epoch boundary "
                f"(send {sig_name} again to kill immediately).",
                flush=True,
            )
            for slot in list(slots.values()):
                if slot.proc.poll() is None:
                    try:
                        slot.proc.send_signal(signal.SIGUSR1)
                    except OSError:
                        pass
        else:
            stop_state["abort"] = True
            print(
                f"\n[{_now()}] Received second {sig_name}: terminating active trials immediately.",
                flush=True,
            )
            for slot in list(slots.values()):
                if slot.proc.poll() is None:
                    try:
                        os.killpg(slot.proc.pid, signal.SIGTERM)
                    except OSError:
                        pass

    prev_sigint = signal.signal(signal.SIGINT, _on_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)

    try:
        while pending or slots:
            # 1. Reap finished subprocesses
            for gpu_idx in list(slots.keys()):
                slot = slots[gpu_idx]
                rc = slot.proc.poll()
                if rc is None:
                    continue
                del slots[gpu_idx]
                elapsed = _fmt_duration(time.time() - slot.start_time)
                slot.log_file.close()
                release_trial_lock(slot.lock_path)

                expected_epochs = int(slot.trial.params.get("epochs", DEFAULT_EPOCHS))
                cont_failed = bool(slot.trial.params.get("continue_if_failed", False))
                post = inspect_trial(slot.trial.output_dir, expected_epochs, cont_failed)

                if rc == 0:
                    if post.status == "collapsed":
                        tag, outcome, detail = "COLLAPSED", "collapsed", None
                    elif post.status == "done":
                        tag, outcome, detail = "DONE", "ok", None
                    else:
                        tag, outcome, detail = "STOPPED", "stopped", f"ep {post.last_epoch}/{expected_epochs}"
                    ep_info = f"ep {post.last_epoch}" if post.last_epoch is not None else "no epochs"
                    print(
                        f"[{_now()}] [gpu {gpu_idx}] {tag:9s} {slot.trial.rel_path} "
                        f"({ep_info}{_last_map_str(post)}, {elapsed})",
                        flush=True,
                    )
                    results.append((slot.trial.rel_path, gpu_idx, outcome, detail))
                else:
                    err = f"exit code {rc}"
                    print(
                        f"[{_now()}] [gpu {gpu_idx}] ERROR     {slot.trial.rel_path} "
                        f"({err}, {elapsed}) — see {slot.log_path}",
                        flush=True,
                    )
                    for line in _tail_lines(slot.log_path):
                        print(f"    | {line}", flush=True)
                    results.append((slot.trial.rel_path, gpu_idx, "error", err))
                    if fail_fast and not stop_state["draining"]:
                        stop_state["draining"] = True
                        print(
                            f"[{_now()}] --fail-fast triggered: stopping queue (active trials will finish current epoch).",
                            flush=True,
                        )
                        for other in slots.values():
                            if other.proc.poll() is None:
                                try:
                                    other.proc.send_signal(signal.SIGUSR1)
                                except OSError:
                                    pass

            # 2. If draining, clear remaining queue and wait only for active slots
            if stop_state["draining"]:
                pending.clear()
                if stop_state["abort"] and slots:
                    # Wait briefly then SIGKILL stragglers
                    time.sleep(1.0)
                    for slot in list(slots.values()):
                        if slot.proc.poll() is None:
                            try:
                                os.killpg(slot.proc.pid, signal.SIGKILL)
                            except OSError:
                                pass
                if not slots:
                    break
                time.sleep(POLL_INTERVAL_SEC)
                continue

            # 3. Launch trials on free GPU slots
            for gpu_idx in active_devices:
                if gpu_idx in slots or not pending:
                    continue
                while pending:
                    trial = pending.popleft()
                    expected_epochs = int(trial.params.get("epochs", DEFAULT_EPOCHS))
                    cont_failed = bool(trial.params.get("continue_if_failed", False))
                    st = inspect_trial(trial.output_dir, expected_epochs, cont_failed)
                    if st.status not in ("new", "resume"):
                        print(
                            f"[{_now()}] [gpu {gpu_idx}] SKIP      {trial.rel_path} "
                            f"(now {st.status})",
                            flush=True,
                        )
                        continue
                    lock_path = acquire_trial_lock(trial.output_dir, gpu_idx)
                    if lock_path is None:
                        print(
                            f"[{_now()}] [gpu {gpu_idx}] SKIP      {trial.rel_path} "
                            f"(claimed by another runner)",
                            flush=True,
                        )
                        continue

                    argv = _build_main_argv(trial, main_parser, log_freq=log_freq)
                    env = os.environ.copy()
                    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
                    env.setdefault("PYTHONUNBUFFERED", "1")

                    log_path = trial.output_dir / "stdout.log"
                    log_file = log_path.open("a", encoding="utf-8")
                    log_file.write(
                        f"\n{'=' * 72}\n"
                        f"[{datetime.now().isoformat(timespec='seconds')}] "
                        f"gpu={gpu_idx} seed={trial.seed} status={st.status}\n"
                        f"cmd: {shlex.join(argv)}\n"
                        f"{'=' * 72}\n"
                    )
                    log_file.flush()

                    try:
                        proc = subprocess.Popen(
                            argv,
                            env=env,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    except BaseException:
                        log_file.close()
                        release_trial_lock(lock_path)
                        raise

                    resume_note = (
                        f"resume from ep {st.last_epoch}"
                        if st.status == "resume" and st.last_epoch is not None
                        else st.status
                    )
                    print(
                        f"[{_now()}] [gpu {gpu_idx}] START     {trial.rel_path} "
                        f"({resume_note}, seed={trial.seed}) -> {log_path}",
                        flush=True,
                    )
                    slots[gpu_idx] = RunningSlot(
                        trial=trial,
                        gpu_idx=gpu_idx,
                        proc=proc,
                        log_path=log_path,
                        log_file=log_file,
                        lock_path=lock_path,
                        start_time=time.time(),
                    )
                    break

            if slots:
                time.sleep(POLL_INTERVAL_SEC)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        for slot in list(slots.values()):
            if slot.proc.poll() is None:
                try:
                    os.killpg(slot.proc.pid, signal.SIGTERM)
                except OSError:
                    pass
                try:
                    slot.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(slot.proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
            slot.log_file.close()
            release_trial_lock(slot.lock_path)

    return results, stop_state["draining"]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-GPU, subprocess-isolated experiment runner for ProtoP-OD."
    )
    parser.add_argument(
        "available_devices",
        default=None,
        nargs="?",
        type=parse_device_list,
        help="Comma-separated physical CUDA device IDs (as shown by nvidia-smi). "
             "Defaults to all idle GPUs (restricted to CUDA_VISIBLE_DEVICES if set).",
    )
    parser.add_argument(
        "-f", "--config",
        dest="experiment_descr_f",
        default="experiments.yaml",
        type=Path,
        help="Experiment description YAML file (default: experiments.yaml).",
    )
    sel_group = parser.add_mutually_exclusive_group()
    sel_group.add_argument(
        "--preset",
        default=None,
        type=str,
        help="Run a named preset from the YAML (e.g. quick, paper, preprint, all).",
    )
    sel_group.add_argument(
        "--exp",
        dest="selected_exps",
        nargs="+",
        default=None,
        help="Experiment selector(s), e.g. `base_config` or `align_coef:proto_align_coef=8.0`.",
    )
    parser.add_argument(
        "--filter",
        dest="filters",
        nargs="+",
        default=None,
        help="Filter trials by parameter value(s), e.g. `--filter proto_align_coef=8.0`.",
    )
    parser.add_argument(
        "--trials",
        default=None,
        type=int,
        help="Override trial_n for all selected experiments (e.g. `--trials 1`).",
    )
    parser.add_argument(
        "--order",
        choices=("resume-first", "seed-interleaved", "yaml"),
        default="resume-first",
        help="Queue execution order (default: resume-first).",
    )
    parser.add_argument(
        "--shard",
        default=None,
        type=parse_shard,
        help="Run only shard K/N (1-indexed, e.g. `--shard 1/2`) of runnable trials.",
    )
    parser.add_argument(
        "--output_root",
        default=Path("exps"),
        type=Path,
        help="Root directory for experiment outputs (default: exps).",
    )
    parser.add_argument(
        "--log_freq",
        default=1000,
        type=int,
        help="Iteration print frequency passed to main.py for stdout.log (default: 1000).",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Drain the queue if any trial exits with a non-zero status.",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List named presets defined in the YAML and exit.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print selected trials and their current status without launching GPUs.",
    )
    parser.add_argument(
        "--print-cmds",
        action="store_true",
        help="Print standalone main.py commands for all pending/resumable trials and exit.",
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> int:
    spec = load_experiments_yaml(args.experiment_descr_f)

    if args.list_presets:
        presets = spec.get("presets") or {}
        if not presets:
            print("No presets defined.")
            return 0
        for name, entry in presets.items():
            desc = (entry or {}).get("description", "")
            n_trials = len(expand_experiments(spec, output_root=args.output_root, preset=name))
            print(f"  {name:<12s} ({n_trials:2d} trials)  {desc}")
        return 0

    selectors = parse_selector_list(args.selected_exps)
    filters = parse_filter_args(args.filters)
    trials = expand_experiments(
        spec,
        output_root=args.output_root,
        preset=args.preset,
        selectors=selectors,
        filters=filters,
        trial_n_override=args.trials,
    )

    # Validate YAML parameters against main.py's parser once up front
    from main import get_args_parser as get_main_parser
    main_parser = get_main_parser()
    for trial in trials:
        _build_main_argv(trial, main_parser, log_freq=args.log_freq)

    classified: List[Tuple[TrialSpec, TrialStatus]] = [
        (
            t,
            inspect_trial(
                t.output_dir,
                expected_epochs=int(t.params.get("epochs", DEFAULT_EPOCHS)),
                continue_if_failed=bool(t.params.get("continue_if_failed", False)),
            ),
        )
        for t in trials
    ]
    ordered = order_trials(classified, args.order)

    counts = {
        s: sum(1 for _, st in ordered if st.status == s)
        for s in ("done", "collapsed", "running", "resume", "new")
    }
    runnable = [t for t, st in ordered if st.status in ("resume", "new")]

    if args.shard is not None:
        k, n = args.shard
        runnable = [t for idx, t in enumerate(runnable) if idx % n == (k - 1)]

    if args.print_cmds:
        for t in runnable:
            print(shlex.join(_build_main_argv(t, main_parser, log_freq=args.log_freq, for_display=True)))
        return 0

    shard_note = f" (shard {args.shard[0]}/{args.shard[1]} -> {len(runnable)} selected)" if args.shard else ""
    print(
        f"Selected {len(ordered)} trial(s): "
        f"{counts['done']} done, {counts['collapsed']} collapsed, {counts['running']} running, "
        f"{counts['resume']} resume, {counts['new']} new{shard_note}"
    )

    if args.dry_run:
        for t, st in ordered:
            extra = ""
            if st.status == "running" and st.lock_info:
                extra = f" (host={st.lock_info.get('host')} pid={st.lock_info.get('pid')} gpu={st.lock_info.get('gpu')})"
            elif st.last_epoch is not None and st.status != "done":
                extra = f" (last_ep={st.last_epoch}/{st.expected_epochs})"
            print(f"  [{st.status.upper():9s}] seed={t.seed:<3d} {t.output_dir}{extra}")
        return 0

    if not runnable:
        print("Nothing to run.")
        return 0

    active_devices = _resolve_gpus(args.available_devices, max_needed=len(runnable))
    print(f"Using physical GPUs {active_devices} (order={args.order})", flush=True)

    results, drained = _run_coordinator(
        runnable,
        active_devices=active_devices,
        main_parser=main_parser,
        log_freq=args.log_freq,
        fail_fast=args.fail_fast,
    )

    n_ok = sum(1 for _, _, st, _ in results if st == "ok")
    n_stopped = sum(1 for _, _, st, _ in results if st == "stopped")
    collapsed = [(p, g) for p, g, st, _ in results if st == "collapsed"]
    errors = [(p, g, e) for p, g, st, e in results if st == "error"]

    print(
        f"\nSummary: {n_ok} done, {n_stopped} stopped cleanly, {len(collapsed)} collapsed, "
        f"{len(errors)} errored (started {len(results)}/{len(runnable)} runnable)"
    )
    for path, gpu in collapsed:
        print(f"  [COLLAPSED] gpu={gpu} {path}")
    for path, gpu, err in errors:
        print(f"  [ERROR]     gpu={gpu} {path} -> {err}")

    if errors:
        return 1
    if drained and n_stopped > 0:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
