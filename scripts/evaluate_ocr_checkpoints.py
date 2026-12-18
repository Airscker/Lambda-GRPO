#!/usr/bin/env python3
"""Offline OCR checkpoint evaluation for SD3/SD3.5 and FLUX LoRA runs.

For each checkpoint, generate images for a fixed prompt set, run OCR, compute
the OCR reward, CER, exact match and substring match, and write the
per-checkpoint summary and the best checkpoint (selection.json).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import atexit
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from multiprocessing.connection import Client
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from Levenshtein import distance
from PIL import Image

from flow_grpo.hf_paths import default_base_model, describe_model_path


TARGET_RE = re.compile(r'"([^"]+)"')
LAMBDA_KEY_RE = re.compile(
    r"(?:phase0|lambda_control)/timestep_(\d+)/.*(?:lambda_center|norm_lambda_center)$"
)

WINDOW_UPDATES = 50


def late_lambda_values(row: dict, late_start: int) -> list[float]:
    """Return one late-step lambda_center per timestep.

    The trainer can log the same per-timestep center under two keys
    (``phase0/...`` and ``lambda_control/.../norm_lambda_center``).  Counting
    both doubled the late-step sum, so keep one value per timestep and prefer
    the ``phase0`` key.
    """
    by_step: dict[int, float] = {}
    for key, value in row.items():
        match = LAMBDA_KEY_RE.search(key)
        if not match or value is None:
            continue
        step = int(match.group(1))
        if step < late_start:
            continue
        if step not in by_step or key.startswith("phase0/"):
            by_step[step] = float(value)
    return [by_step[step] for step in sorted(by_step)]


@dataclass(frozen=True)
class OcrResult:
    target_text: str
    recognized_text: str
    normalized_target: str
    normalized_recognized: str
    edit_distance: int
    cer: float
    exact_match: bool
    substring_match: bool
    ocr_reward: float
    repo_ocr_reward: float


class SubprocessPaddleOCR:
    """Expose PaddleOCR's ``ocr`` API through a CUDA-hidden CPU worker.

    PaddlePaddle 2.6.2 can segfault during CPU predictor construction when a
    CUDA device is visible, even with ``use_gpu=False``.  The worker runs the
    same CPU predictor, so OCR outputs are unchanged.
    """

    def __init__(self, cache_root: Path):
        socket_root = Path(os.environ.get("FLOW_GRPO_OCR_SOCKET_DIR", tempfile.gettempdir()))
        self.address = str(socket_root / f"flow_grpo_eval_ocr_{os.getpid()}_{uuid.uuid4().hex}.sock")
        self.authkey = uuid.uuid4().hex
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        worker_log = cache_root / f"eval_worker_{os.getpid()}.log"
        worker_log.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = worker_log.open("a", encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("ocr_eval_worker.py")),
             "--address", self.address, "--authkey", self.authkey, "--cache-root", str(cache_root)],
            env=environment, stdout=self.log_handle, stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 180.0
        self.connection = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"OCR worker failed during initialization; see {worker_log}")
            if os.path.exists(self.address):
                try:
                    self.connection = Client(self.address, authkey=self.authkey.encode("ascii"))
                    break
                except (ConnectionError, OSError):
                    pass
            time.sleep(0.1)
        if self.connection is None:
            self.close()
            raise TimeoutError(f"OCR worker initialization timed out; see {worker_log}")
        atexit.register(self.close)

    def ocr(self, image, cls: bool = False):
        if cls:
            raise ValueError("Angle classification is disabled by the evaluation protocol")
        self.connection.send(("ocr", image))
        status, payload = self.connection.recv()
        if status != "ok":
            raise RuntimeError(f"OCR worker failed: {payload}")
        return payload

    def close(self):
        connection = getattr(self, "connection", None)
        if connection is not None:
            try:
                connection.send(("close",))
            except (BrokenPipeError, EOFError, OSError):
                pass
            try:
                connection.close()
            except OSError:
                pass
            self.connection = None
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)
        log_handle = getattr(self, "log_handle", None)
        if log_handle is not None and not log_handle.closed:
            log_handle.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        default=None,
        help="Local directory or Hugging Face id (default: $SD35_MODEL or $FLUX_MODEL, else the public id)",
    )
    parser.add_argument("--pipeline", choices=["sd3", "flux"], default="sd3")
    parser.add_argument("--run-dir", required=True, help="Training run directory containing checkpoints/")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prompts-file", default="dataset/ocr/test.txt")
    parser.add_argument("--prompt-offset", type=int, default=80)
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument(
        "--prompt-indices-file",
        default=None,
        help=(
            "Optional file with 0-based prompt indices, one per line. "
            "When set, prompt-offset and num-prompts are ignored."
        ),
    )
    parser.add_argument("--seed-start", type=int, default=3001)
    parser.add_argument("--checkpoints", default="all", help="'all' or comma-separated step numbers")
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--late-start", type=int, default=5)
    parser.add_argument(
        "--lambda-budget",
        type=float,
        default=None,
        help="Optional late-lambda budget for constrained checkpoint selection.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate images even if per-image eval rows already exist.",
    )
    args = parser.parse_args()
    if args.base_model is None:
        args.base_model = default_base_model(args.pipeline)
    return args


def torch_dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def extract_target(prompt: str) -> str:
    match = TARGET_RE.search(prompt)
    if not match:
        raise ValueError(f"Prompt does not contain quoted OCR target: {prompt}")
    return match.group(1)


def load_prompt_indices(path: Path) -> list[int]:
    indices = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        indices.append(int(line))
    if len(indices) != len(set(indices)):
        raise ValueError(f"Prompt indices contain duplicates: {path}")
    return indices


def load_prompts(
    path: Path,
    offset: int,
    limit: int,
    indices_file: Path | None = None,
) -> list[tuple[int, str]]:
    prompts = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if indices_file is None:
        indices = list(range(offset, offset + limit))
    else:
        indices = load_prompt_indices(indices_file)

    if not indices:
        raise ValueError("No prompts selected")
    bad = [idx for idx in indices if idx < 0 or idx >= len(prompts)]
    if bad:
        raise ValueError(f"Prompt indices out of range for {path}: {bad[:10]}")

    selected = [(idx, prompts[idx]) for idx in indices]
    for _, prompt in selected:
        extract_target(prompt)
    return selected


def discover_checkpoints(run_dir: Path, checkpoints: str) -> list[tuple[int, Path]]:
    checkpoint_root = run_dir / "checkpoints"
    if checkpoints == "all":
        found = []
        for path in checkpoint_root.glob("checkpoint-*"):
            suffix = path.name.split("-")[-1]
            if suffix.isdigit() and (path / "lora").exists():
                found.append((int(suffix), path / "lora"))
        return sorted(found)

    requested = []
    for raw_step in checkpoints.split(","):
        step = int(raw_step.strip())
        lora = checkpoint_root / f"checkpoint-{step}" / "lora"
        if not lora.exists():
            raise FileNotFoundError(f"Missing LoRA checkpoint: {lora}")
        requested.append((step, lora))
    return requested


def find_metrics_jsonl(run_dir: Path) -> Path | None:
    candidates = list(run_dir.glob("*/metrics.jsonl")) + list(run_dir.glob("metrics.jsonl"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_training_metrics(run_dir: Path) -> list[dict]:
    metrics_path = find_metrics_jsonl(run_dir)
    if metrics_path is None:
        return []
    rows = []
    for line in metrics_path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def training_metrics_for_step(rows: list[dict], checkpoint_step: int, late_start: int) -> dict:
    if not rows:
        return {}
    eligible = [row for row in rows if int(row.get("global_step", -1)) <= checkpoint_step]
    if not eligible:
        return {}
    row = eligible[-1]
    lambda_values = late_lambda_values(row, late_start)
    # Single-update snapshots are noisy (the first reuse pass reads zero), so
    # also report means over the updates preceding the checkpoint.
    window = eligible[-WINDOW_UPDATES:]
    window_lambda = [
        float(np.mean(values))
        for values in (late_lambda_values(item, late_start) for item in window)
        if values
    ]
    window_clip = [float(item["clipfrac"]) for item in window if item.get("clipfrac") is not None]
    result = {
        "train_global_step": row.get("global_step"),
        "train_reward_avg": row.get("reward_avg"),
        "train_reward_ocr": row.get("reward_ocr"),
        "train_reward_pickscore": row.get("reward_pickscore"),
        "train_path_ess": row.get("phase0/path_ess"),
        "train_clipfrac": row.get("clipfrac"),
    }
    if lambda_values:
        result["train_late_lambda_sum"] = float(sum(lambda_values))
        result["train_late_lambda_mean"] = float(np.mean(lambda_values))
        result["train_late_lambda_max"] = float(max(lambda_values))
    if window_lambda:
        result["train_late_lambda_window_mean"] = float(np.mean(window_lambda))
        result["train_late_lambda_window_updates"] = len(window_lambda)
    if window_clip:
        result["train_clipfrac_window_mean"] = float(np.mean(window_clip))
    return {key: value for key, value in result.items() if value is not None}


def ocr_image(ocr, image: Image.Image, target_text: str) -> OcrResult:
    result = ocr.ocr(np.array(image), cls=False)
    recognized = ""
    if result and result[0]:
        recognized = "".join(res[1][0] for res in result[0] if res[1][1] > 0)
    normalized_target = normalize_text(target_text)
    normalized_recognized = normalize_text(recognized)
    substring_match = normalized_target in normalized_recognized
    edit = 0 if substring_match else distance(normalized_recognized, normalized_target)
    edit = min(edit, len(normalized_target))
    cer = edit / max(1, len(normalized_target))
    # Match flow_grpo.ocr.OcrScorer: remove spaces/lowercase, reward substring
    # hits with 1.0, otherwise use clamped Levenshtein distance.
    repo_ocr_reward = 1.0 - cer
    return OcrResult(
        target_text=target_text,
        recognized_text=recognized,
        normalized_target=normalized_target,
        normalized_recognized=normalized_recognized,
        edit_distance=edit,
        cer=cer,
        exact_match=normalized_recognized == normalized_target,
        substring_match=substring_match,
        ocr_reward=repo_ocr_reward,
        repo_ocr_reward=repo_ocr_reward,
    )


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def select_checkpoints(summary_rows: list[dict], lambda_budget: float | None) -> dict:
    if not summary_rows:
        return {}
    best_reward = max(summary_rows, key=lambda row: row["mean_ocr_reward"])
    selection = {
        "best_by_mean_ocr_reward": best_reward,
        "selection_rule": "highest held-out mean OCR reward",
    }
    if lambda_budget is not None:
        feasible = [
            row
            for row in summary_rows
            if row.get("train_late_lambda_sum") is not None
            and row["train_late_lambda_sum"] <= lambda_budget
        ]
        selection["lambda_budget"] = lambda_budget
        selection["best_reward_under_lambda_budget"] = (
            max(feasible, key=lambda row: row["mean_ocr_reward"]) if feasible else None
        )
    return selection


def load_pipeline(args: argparse.Namespace, lora_path: Path):
    from peft import PeftModel

    if args.pipeline == "sd3":
        from diffusers import StableDiffusion3Pipeline

        pipe = StableDiffusion3Pipeline.from_pretrained(
            args.base_model,
            torch_dtype=torch_dtype(args.torch_dtype),
        )
    elif args.pipeline == "flux":
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(
            args.base_model,
            torch_dtype=torch_dtype(args.torch_dtype),
            low_cpu_mem_usage=True,
        )
    else:
        raise ValueError(f"Unsupported pipeline: {args.pipeline}")

    pipe = pipe.to(args.device)
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(lora_path))
    pipe.transformer.set_adapter("default")
    pipe = pipe.to(args.device)
    pipe.set_progress_bar_config(disable=False)
    return pipe


def batched(items: list[tuple[int, str]], batch_size: int):
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    prompt_indices_file = Path(args.prompt_indices_file) if args.prompt_indices_file else None
    prompts = load_prompts(
        Path(args.prompts_file),
        args.prompt_offset,
        args.num_prompts,
        prompt_indices_file,
    )
    checkpoints = discover_checkpoints(run_dir, args.checkpoints)
    training_rows = load_training_metrics(run_dir)

    metadata = {
        "base_model": describe_model_path(args.base_model),
        "pipeline": args.pipeline,
        "run_dir": str(run_dir.resolve()),
        "prompts_file": str(Path(args.prompts_file).resolve()),
        "prompt_offset": args.prompt_offset,
        "num_prompts": args.num_prompts,
        "prompt_indices_file": str(prompt_indices_file.resolve()) if prompt_indices_file else None,
        "num_selected_prompts": len(prompts),
        "selected_prompt_indices": [idx for idx, _ in prompts],
        "seed_start": args.seed_start,
        "checkpoints": [step for step, _ in checkpoints],
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "height": args.height,
        "width": args.width,
        "batch_size": args.batch_size,
        "late_start": args.late_start,
        "lambda_budget": args.lambda_budget,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    cache_root = Path(
        os.environ.get(
            "FLOW_GRPO_OCR_CACHE",
            Path.home() / ".cache" / "flow_grpo" / "paddleocr",
        )
    )
    ocr = SubprocessPaddleOCR(cache_root)
    all_rows: list[dict] = []
    summary_rows: list[dict] = []

    for checkpoint_step, lora_path in checkpoints:
        checkpoint_rows_path = out_dir / f"checkpoint-{checkpoint_step}_per_image.jsonl"
        if checkpoint_rows_path.exists() and not args.overwrite:
            rows = [json.loads(line) for line in checkpoint_rows_path.read_text().splitlines() if line]
        else:
            pipe = load_pipeline(args, lora_path)

            rows = []
            for batch_start, prompt_batch in batched(prompts, args.batch_size):
                batch_prompts = [prompt for _, prompt in prompt_batch]
                dataset_prompt_indices = [idx for idx, _ in prompt_batch]
                seeds = [args.seed_start + idx for idx in dataset_prompt_indices]
                generators = [
                    torch.Generator(device=args.device).manual_seed(seed)
                    for seed in seeds
                ]
                images = pipe(
                    batch_prompts,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    height=args.height,
                    width=args.width,
                    generator=generators,
                ).images
                for offset, ((dataset_prompt_idx, prompt), seed, image) in enumerate(
                    zip(prompt_batch, seeds, images),
                    start=1,
                ):
                    prompt_idx = batch_start + offset
                    target_text = extract_target(prompt)
                    image_path = (
                        images_dir
                        / f"checkpoint-{checkpoint_step}_prompt{prompt_idx:03d}_seed{seed}.png"
                    )
                    image.save(image_path)
                    ocr_result = ocr_image(ocr, image, target_text)
                    rows.append(
                        {
                            "checkpoint_step": checkpoint_step,
                            "prompt_idx": prompt_idx,
                            "dataset_prompt_idx": dataset_prompt_idx,
                            "seed": seed,
                            "prompt": prompt,
                            "target_text": ocr_result.target_text,
                            "recognized_text": ocr_result.recognized_text,
                            "normalized_target": ocr_result.normalized_target,
                            "normalized_recognized": ocr_result.normalized_recognized,
                            "edit_distance": ocr_result.edit_distance,
                            "cer": ocr_result.cer,
                            "exact_match": ocr_result.exact_match,
                            "substring_match": ocr_result.substring_match,
                            "ocr_reward": ocr_result.ocr_reward,
                            "repo_ocr_reward": ocr_result.repo_ocr_reward,
                            "image_path": str(image_path),
                        }
                    )

            del pipe
            torch.cuda.empty_cache()
            write_jsonl(checkpoint_rows_path, rows)

        train_metrics = training_metrics_for_step(training_rows, checkpoint_step, args.late_start)
        summary = {
            "checkpoint_step": checkpoint_step,
            "num_images": len(rows),
            "mean_ocr_reward": float(np.mean([row["ocr_reward"] for row in rows])),
            "mean_repo_ocr_reward": float(
                np.mean([row.get("repo_ocr_reward", row["ocr_reward"]) for row in rows])
            ),
            "mean_cer": float(np.mean([row["cer"] for row in rows])),
            "exact_match_rate": float(np.mean([row["exact_match"] for row in rows])),
            "substring_match_rate": float(np.mean([row["substring_match"] for row in rows])),
            **train_metrics,
        }
        summary_rows.append(summary)
        all_rows.extend(rows)

    write_jsonl(out_dir / "per_image.jsonl", all_rows)
    write_csv(out_dir / "checkpoint_summary.csv", summary_rows)
    (out_dir / "selection.json").write_text(
        json.dumps(select_checkpoints(summary_rows, args.lambda_budget), indent=2),
        encoding="utf-8",
    )

    print(f"Wrote offline eval to {out_dir}")
    print(json.dumps(select_checkpoints(summary_rows, args.lambda_budget), indent=2))


if __name__ == "__main__":
    main()
