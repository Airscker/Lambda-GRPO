#!/usr/bin/env python3
"""Train campaign runs, one GPU per run, several runs in parallel.

    python scripts/campaign/train.py RUN [RUN ...] --gpus 0,1,2,3

RUN is a run name of config/campaign.py (BACKBONE-TASK-METHOD-BUDGET[-lrLR]
[-reuseN][-clipC][-seedS]) or of config/diffusionnft.py
(sd35-TASK-nft-BUDGET-lrLR[-seedS], requires $NFT_ROOT). A run whose final
checkpoint or stall.json exists is skipped unless --force is given.

A run stopped by the zero-advantage stall rule (50 consecutive sampling epochs
in which every group has zero advantage) writes stall.json; it is a finished
run, evaluated on the checkpoints it saved.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    CAMPAIGN,
    PROCESS_LOGS,
    ROOT,
    checkpoint_dir,
    environment,
    final_step,
    is_nft,
    now,
    parse_gpus,
    parse_run,
    run_logged,
    run_on_gpus,
    stalled,
    trained,
)


def nft_root() -> Path:
    if "NFT_ROOT" not in os.environ:
        raise SystemExit("Set NFT_ROOT to a patched DiffusionNFT checkout (see scripts/diffusionnft/).")
    return Path(os.environ["NFT_ROOT"]).resolve()


def command_for(name: str) -> tuple[list[str], Path, dict | None]:
    if is_nft(name):
        root = nft_root()
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            str(root / "scripts" / "train_nft_sd3.py"),
            "--config",
            f"{ROOT}/config/diffusionnft.py:{name}",
        ]
        # DiffusionNFT imports its own flow_grpo package.
        extra = {"PYTHONPATH": str(root), "NFT_ROOT": str(root)}
        return command, root, extra
    backbone = parse_run(name)["backbone"]
    script = {"sd35": "train_sd3.py", "flux": "train_flux.py"}[backbone]
    command = [sys.executable, str(ROOT / "scripts" / script), "--config", f"config/campaign.py:{name}"]
    return command, ROOT, None


def run_one(name: str, gpu: str, force: bool = False) -> dict:
    if trained(name) and not force:
        return {"run": name, "gpu": gpu, "state": "skipped_complete"}
    command, cwd, extra = command_for(name)
    started = now()
    code = run_logged(command, gpu, PROCESS_LOGS / f"{name}.log", cwd=cwd, env=environment(gpu, extra))
    if code == 0 and checkpoint_dir(name, final_step(name)).exists():
        state = "complete"
    elif code == 0 and stalled(name):
        state = "stalled"
    else:
        state = "failed"
    return {"run": name, "gpu": gpu, "state": state, "returncode": code, "started_at": started, "finished_at": now()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--force", action="store_true", help="Retrain runs that already finished")
    args = parser.parse_args()
    names = list(dict.fromkeys(args.runs))
    for name in names:
        parse_run(name)
    print(f"Campaign directory: {CAMPAIGN}", flush=True)
    results = run_on_gpus(names, parse_gpus(args.gpus), lambda name, gpu: run_one(name, gpu, args.force))
    if any(result["state"] == "failed" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
