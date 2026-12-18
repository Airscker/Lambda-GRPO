"""Shared paths and helpers of the campaign scripts.

Layout under $CAMPAIGN_DIR (default: logs/campaign):

    <run name>/checkpoints/checkpoint-<step>/lora   LoRA checkpoints of a run
    <run name>/stall.json                          written when the zero-advantage stall rule stops a run
    process_logs/<run name>.log                    stdout/stderr of training and evaluation
    eval/tuning/<group>/                           learning-rate screens
    eval/full/{screen,validation,test}/<run name>/ checkpoint selection and test evaluation
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(os.environ.get("CAMPAIGN_DIR", ROOT / "logs" / "campaign")).resolve()
EVAL_FULL = CAMPAIGN / "eval" / "full"
EVAL_TUNING = CAMPAIGN / "eval" / "tuning"
PROCESS_LOGS = CAMPAIGN / "process_logs"

BUDGET_STEPS = {"smoke": 20, "tune": 80, "full": 480}
CHECKPOINT_EVERY = {"smoke": 10, "tune": 20, "full": 20}

# DiffusionNFT runs: (epochs, checkpoint cadence in epochs) and optimizer updates per epoch.
NFT_BUDGETS = {"smoke": (3, 1), "full": (81, 4)}
NFT_UPDATES_PER_EPOCH = {"pickscore": 1, "ocr": 2}

SPLITS = ROOT / "dataset" / "splits"
PICKSCORE_SPLIT = ROOT / "dataset" / "pickscore_sfw_trainval_seed20260519"
PRIMARY_METRIC = {"pickscore": "mean_pickscore", "ocr": "mean_ocr_reward", "geneval": "mean_geneval"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_run(name: str) -> dict:
    """BACKBONE-TASK-METHOD-BUDGET[-options] -> its fields."""
    parts = name.split("-")
    if len(parts) < 4:
        raise ValueError(f"Not a campaign run name: {name}")
    backbone, task, method, budget = parts[:4]
    options = {}
    for option in parts[4:]:
        for key in ("lr", "reuse", "clip", "seed"):
            if option.startswith(key):
                options[key] = option[len(key):]
                break
    return {"backbone": backbone, "task": task, "method": method, "budget": budget, **options}


def is_nft(name: str) -> bool:
    return parse_run(name)["method"] == "nft"


def checkpoint_dir(name: str, step: int) -> Path:
    return CAMPAIGN / name / "checkpoints" / f"checkpoint-{step}" / "lora"


def final_step(name: str) -> int:
    run = parse_run(name)
    if run["method"] == "nft":
        epochs, _ = NFT_BUDGETS[run["budget"]]
        return (epochs - 1) * NFT_UPDATES_PER_EPOCH[run["task"]]
    return BUDGET_STEPS[run["budget"]]


def stalled(name: str) -> bool:
    return (CAMPAIGN / name / "stall.json").exists()


def trained(name: str) -> bool:
    return stalled(name) or checkpoint_dir(name, final_step(name)).exists()


def saved_steps(name: str) -> list[int]:
    root = CAMPAIGN / name / "checkpoints"
    steps = []
    for path in root.glob("checkpoint-*"):
        if (path / "lora").exists():
            steps.append(int(path.name.split("-")[1]))
    return sorted(steps)


def environment(gpu: str, extra: dict | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu,
            "CAMPAIGN_DIR": str(CAMPAIGN),
            "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH", "")])),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
            "WANDB_MODE": "disabled",
        }
    )
    if extra:
        env.update(extra)
    return env


def run_logged(command: list[str], gpu: str, log_path: Path, cwd: Path = ROOT, env: dict | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{now()}] GPU {gpu}: {' '.join(command)}\n")
        log.flush()
        process = subprocess.run(
            command,
            cwd=cwd,
            env=env if env is not None else environment(gpu),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return process.returncode


def run_checked(command: list[str], gpu: str, log_path: Path) -> None:
    code = run_logged(command, gpu, log_path)
    if code != 0:
        raise RuntimeError(f"Command failed with exit code {code}; see {log_path}")


def evaluator(task: str) -> str:
    return str(ROOT / "scripts" / f"evaluate_{task}_checkpoints.py")


def eval_command(name: str, out_dir: Path, split: str, checkpoints: str, guidance: str | None = None) -> list[str]:
    """Evaluator command for one run on one split (tuning, validation or test)."""
    run = parse_run(name)
    task = run["task"]
    command = [
        sys.executable,
        evaluator(task),
        "--pipeline",
        "sd3" if run["backbone"] == "sd35" else "flux",
        "--run-dir",
        str(CAMPAIGN / name),
        "--out-dir",
        str(out_dir),
        "--checkpoints",
        checkpoints,
        "--torch-dtype",
        "bf16",
    ]
    if guidance is not None:
        command += ["--guidance-scale", guidance]
    if task == "pickscore":
        prompts, count = {
            "tuning": ("validation.txt", "64"),
            "validation": ("validation.txt", "256"),
            "test": ("test.txt", "1024"),
        }[split]
        command += [
            "--method", name,
            "--prompts-file", str(PICKSCORE_SPLIT / prompts),
            "--num-prompts", count,
            "--batch-size", "4",
        ]
    elif task == "ocr":
        command += [
            "--prompt-indices-file", str(SPLITS / f"ocr_{split}_indices.txt"),
            "--batch-size", "4",
        ]
    elif task == "geneval":
        command += [
            "--method", name,
            "--prompt-indices-file", str(SPLITS / f"geneval_{split}_indices.txt"),
            "--generation-batch-size", "4",
            "--batch-size", "16",
        ]
    else:
        raise ValueError(f"Unknown task: {task}")
    return command


def read_selection(name: str, out_dir: Path) -> tuple[float, int]:
    """(primary metric, checkpoint step) of the best checkpoint in an evaluator output."""
    task = parse_run(name)["task"]
    payload = read_json(out_dir / "selection.json")
    row = payload["best_by_mean_ocr_reward"] if task == "ocr" else payload[name]
    return float(row[PRIMARY_METRIC[task]]), int(row["checkpoint_step"])


def run_on_gpus(items: Iterable, gpus: list[str], job: Callable[[object, str], dict]) -> list[dict]:
    """Run job(item, gpu) for every item, one item per GPU at a time."""
    work: queue.Queue = queue.Queue()
    for item in items:
        work.put(item)
    results: list[dict] = []
    lock = threading.Lock()

    def worker(gpu: str) -> None:
        while True:
            try:
                item = work.get_nowait()
            except queue.Empty:
                return
            try:
                result = job(item, gpu)
            except Exception as exc:  # report and continue with the next item
                result = {"item": str(item), "gpu": gpu, "state": "failed", "error": repr(exc)}
            with lock:
                results.append(result)
                print(json.dumps(result), flush=True)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def parse_gpus(text: str) -> list[str]:
    gpus = [gpu.strip() for gpu in text.split(",") if gpu.strip()]
    if not gpus:
        raise SystemExit("No GPUs selected")
    return gpus
