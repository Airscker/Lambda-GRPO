#!/usr/bin/env python3
"""Offline GenEval checkpoint evaluation for SD3/SD3.5 and FLUX LoRA runs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image

from flow_grpo import rewards
from flow_grpo.hf_paths import default_base_model, describe_model_path


LAMBDA_KEY_RE = re.compile(r"(?:phase0|lambda_control)/timestep_(\d+)/.*lambda_center$")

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        default=None,
        help="Local directory or Hugging Face id (default: $SD35_MODEL or $FLUX_MODEL, else the public id)",
    )
    parser.add_argument("--pipeline", choices=["sd3", "flux"], default="sd3")
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--metadata-file", default="dataset/geneval/test_metadata.jsonl")
    parser.add_argument("--prompt-offset", type=int, default=0)
    parser.add_argument("--num-prompts", type=int, default=128)
    parser.add_argument("--prompt-indices-file", default=None)
    parser.add_argument("--seed-start", type=int, default=12001)
    parser.add_argument("--checkpoints", default="20,40,60,80")
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--generation-batch-size", type=int, default=4)
    parser.add_argument("--late-start", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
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


def load_prompt_indices(path: Path) -> list[int]:
    indices = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            indices.append(int(line))
    if len(indices) != len(set(indices)):
        raise ValueError(f"Prompt indices contain duplicates: {path}")
    return indices


def load_metadata(
    path: Path,
    offset: int,
    limit: int,
    indices_file: Path | None,
) -> list[tuple[int, dict]]:
    metadatas = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    indices = load_prompt_indices(indices_file) if indices_file else list(range(offset, offset + limit))
    if not indices:
        raise ValueError("No prompts selected")
    bad = [idx for idx in indices if idx < 0 or idx >= len(metadatas)]
    if bad:
        raise ValueError(f"Prompt indices out of range for {path}: {bad[:10]}")
    return [(idx, metadatas[idx]) for idx in indices]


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
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def load_training_metrics(run_dir: Path) -> list[dict]:
    metrics_path = find_metrics_jsonl(run_dir)
    if metrics_path is None:
        return []
    return [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
        "train_reward_geneval": row.get("reward_geneval"),
        "train_reward_avg": row.get("reward_avg"),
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


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def score_images(
    scorer,
    images: list[Image.Image],
    prompts: list[str],
    metadatas: list[dict],
    batch_size: int,
) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = defaultdict(list)
    np_images = [np.asarray(image.convert("RGB")) for image in images]
    for start in range(0, len(images), batch_size):
        batch_images = np_images[start : start + batch_size]
        batch_prompts = prompts[start : start + batch_size]
        batch_metadatas = metadatas[start : start + batch_size]
        score_details, _ = scorer(batch_images, batch_prompts, batch_metadatas, only_strict=False)
        for key, values in score_details.items():
            if isinstance(values, torch.Tensor):
                values = values.detach().float().cpu().numpy()
            if isinstance(values, np.ndarray):
                values = values.tolist()
            merged[key].extend(float(value) for value in values)
    return dict(merged)


def mean_non_sentinel(values: list[float], sentinel: float = -10.0) -> float | None:
    valid = [value for value in values if value != sentinel]
    if not valid:
        return None
    return float(np.mean(valid))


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


def batched(items, batch_size: int):
    if batch_size < 1:
        raise ValueError("--generation-batch-size must be >= 1")
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def main() -> None:
    args = parse_args()
    if len(args.run_dir) != len(args.method):
        raise ValueError("--run-dir and --method must be repeated the same number of times")

    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    prompt_indices_file = Path(args.prompt_indices_file) if args.prompt_indices_file else None
    metadata_items = load_metadata(
        Path(args.metadata_file),
        args.prompt_offset,
        args.num_prompts,
        prompt_indices_file,
    )
    scorer = rewards.multi_score(args.device, {"geneval": 1.0})
    all_rows: list[dict] = []
    summary_rows: list[dict] = []

    metadata = {
        "base_model": describe_model_path(args.base_model),
        "pipeline": args.pipeline,
        "run_dirs": [str(Path(path).resolve()) for path in args.run_dir],
        "methods": args.method,
        "metadata_file": str(Path(args.metadata_file).resolve()),
        "prompt_offset": args.prompt_offset,
        "num_prompts": args.num_prompts,
        "prompt_indices_file": str(prompt_indices_file.resolve()) if prompt_indices_file else None,
        "num_selected_prompts": len(metadata_items),
        "selected_prompt_indices": [idx for idx, _ in metadata_items],
        "seed_start": args.seed_start,
        "checkpoints": args.checkpoints,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "height": args.height,
        "width": args.width,
        "generation_batch_size": args.generation_batch_size,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    for run_dir_raw, method in zip(args.run_dir, args.method):
        run_dir = Path(run_dir_raw)
        checkpoints = discover_checkpoints(run_dir, args.checkpoints)
        training_rows = load_training_metrics(run_dir)
        for checkpoint_step, lora_path in checkpoints:
            safe_method = method.replace("/", "_").replace(" ", "_")
            rows_path = out_dir / f"{safe_method}_checkpoint-{checkpoint_step}_per_image.jsonl"
            if rows_path.exists() and not args.overwrite:
                rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            else:
                pipe = load_pipeline(args, lora_path)

                images: list[Image.Image] = []
                prompts: list[str] = []
                metadatas: list[dict] = []
                rows = []
                for batch_start, metadata_batch in batched(
                    metadata_items, args.generation_batch_size
                ):
                    batch_prompts = [item[1]["prompt"] for item in metadata_batch]
                    dataset_prompt_indices = [item[0] for item in metadata_batch]
                    seeds = [args.seed_start + index for index in dataset_prompt_indices]
                    generators = [
                        torch.Generator(device=args.device).manual_seed(seed)
                        for seed in seeds
                    ]
                    batch_images = pipe(
                        batch_prompts,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        height=args.height,
                        width=args.width,
                        generator=generators,
                    ).images
                    for offset, ((dataset_prompt_idx, prompt_metadata), seed, image) in enumerate(
                        zip(metadata_batch, seeds, batch_images), start=1
                    ):
                        prompt_idx = batch_start + offset
                        prompt = prompt_metadata["prompt"]
                        image_path = (
                            images_dir
                            / f"{safe_method}_checkpoint-{checkpoint_step}_prompt{prompt_idx:04d}_seed{seed}.png"
                        )
                        image.save(image_path)
                        images.append(image)
                        prompts.append(prompt)
                        metadatas.append(prompt_metadata)
                        rows.append(
                            {
                                "method": method,
                                "checkpoint_step": checkpoint_step,
                                "prompt_idx": prompt_idx,
                                "dataset_prompt_idx": dataset_prompt_idx,
                                "seed": seed,
                                "prompt": prompt,
                                "tag": prompt_metadata.get("tag"),
                                "image_path": str(image_path),
                            }
                        )

                score_details = score_images(scorer, images, prompts, metadatas, args.batch_size)
                for row_idx, row in enumerate(rows):
                    for key, values in score_details.items():
                        row[key] = values[row_idx]

                del pipe
                torch.cuda.empty_cache()
                write_jsonl(rows_path, rows)

            train_metrics = training_metrics_for_step(training_rows, checkpoint_step, args.late_start)
            geneval_values = [row["geneval"] for row in rows]
            summary = {
                "method": method,
                "checkpoint_step": checkpoint_step,
                "num_images": len(rows),
                "mean_geneval": float(np.mean(geneval_values)),
                "std_geneval": float(np.std(geneval_values)),
                "mean_accuracy": float(np.mean([row["accuracy"] for row in rows])),
                "mean_strict_accuracy": float(np.mean([row["strict_accuracy"] for row in rows])),
                **train_metrics,
            }
            for key in sorted({key for row in rows for key in row if key.endswith("_accuracy")}):
                values = [row[key] for row in rows if key in row]
                mean_value = mean_non_sentinel(values)
                if mean_value is not None:
                    summary[f"mean_{key}_valid"] = mean_value
            summary_rows.append(summary)
            all_rows.extend(rows)

    grouped = defaultdict(list)
    for row in summary_rows:
        grouped[row["method"]].append(row)
    selection = {
        method: max(rows, key=lambda row: row["mean_geneval"])
        for method, rows in grouped.items()
    }
    if summary_rows:
        selection["best_overall"] = max(summary_rows, key=lambda row: row["mean_geneval"])

    write_jsonl(out_dir / "per_image.jsonl", all_rows)
    write_csv(out_dir / "checkpoint_summary.csv", summary_rows)
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"Wrote GenEval eval to {out_dir}")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
