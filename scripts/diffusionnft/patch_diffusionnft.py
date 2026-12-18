#!/usr/bin/env python3
"""Prepare a DiffusionNFT checkout for the matched comparison.

    git clone https://github.com/NVlabs/DiffusionNFT && git -C DiffusionNFT checkout cbb14f8
    python scripts/diffusionnft/patch_diffusionnft.py DiffusionNFT

Two reward-loading changes; the training method and the reward values are untouched:

1. OCR: flow_grpo/ocr.py of DiffusionNFT is replaced by this repository's
   flow_grpo/ocr.py, and flow_grpo/ocr_worker.py is added. The scoring
   function is the same; PaddleOCR runs in a CPU-only child process because
   PaddlePaddle can crash when a CUDA device is visible to its process.
2. PickScore: flow_grpo/pickscore_scorer.py loads the processor and model with
   CLIPProcessor / CLIPModel, as this repository's PickScore scorer does,
   instead of AutoProcessor / AutoModel.

The original files are kept next to the patched ones with a .orig suffix.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_COMMIT = "cbb14f8"

PICKSCORE_EDITS = [
    ("from transformers import AutoProcessor, AutoModel", "from transformers import CLIPProcessor, CLIPModel"),
    ("AutoProcessor.from_pretrained(processor_path)", "CLIPProcessor.from_pretrained(processor_path)"),
    ("AutoModel.from_pretrained(model_path)", "CLIPModel.from_pretrained(model_path)"),
]


def backup(path: Path) -> None:
    original = path.with_name(path.name + ".orig")
    if path.exists() and not original.exists():
        shutil.copyfile(path, original)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("nft_root", type=Path)
    args = parser.parse_args()
    nft = args.nft_root.resolve()
    package = nft / "flow_grpo"
    if not (nft / "scripts" / "train_nft_sd3.py").exists():
        raise SystemExit(f"{nft} is not a DiffusionNFT checkout")

    try:
        head = subprocess.check_output(["git", "-C", str(nft), "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        if not head.startswith(UPSTREAM_COMMIT):
            print(f"warning: checkout is at {head}; the comparison used commit {UPSTREAM_COMMIT}")
    except (OSError, subprocess.CalledProcessError):
        print("warning: could not read the checkout's git commit")

    for name in ("ocr.py", "ocr_worker.py"):
        backup(package / name)
        shutil.copyfile(ROOT / "flow_grpo" / name, package / name)

    scorer = package / "pickscore_scorer.py"
    text = (scorer.with_name(scorer.name + ".orig") if scorer.with_name(scorer.name + ".orig").exists() else scorer).read_text()
    backup(scorer)
    for old, new in PICKSCORE_EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"Unexpected pickscore_scorer.py: cannot find {old!r}")
        text = text.replace(old, new)
    scorer.write_text(text)
    print(f"Patched {nft}")


if __name__ == "__main__":
    main()
