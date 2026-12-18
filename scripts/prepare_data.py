#!/usr/bin/env python3
"""Prepare the prompt sets and the fixed evaluation splits.

The prompt files come from the Flow-GRPO repository
(https://github.com/yifan123/flow_grpo). This script copies the files the
experiments use into ``dataset/``, checks them against the expected SHA-256
digests, and regenerates every derived split deterministically:

    dataset/ocr/{train,test}.txt                      hard-OCR prompts
    dataset/pickscore/{train,test}.txt                prompts of the tiny-SD3 runs
    dataset/pickscore_sfw/{train,test}.txt            PickScore prompts
    dataset/geneval/{train,test}_metadata.jsonl       GenEval prompts
    dataset/pickscore_sfw_trainval_seed20260519/      PickScore train / validation (256) / test (1,024)
    dataset/splits/                                   OCR and GenEval validation / tuning / test indices
    dataset/nft/{ocr,pickscore}/                      prompt files read by DiffusionNFT

Checkpoints are selected on validation prompts only: a tuning subset (the first
64 validation prompts) screens checkpoints, the full validation split confirms
the choice, and the selected checkpoint is evaluated once on the test split.

Usage:
    python scripts/prepare_data.py --flow-grpo-root /path/to/flow_grpo
"""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILES = {
    "ocr/train.txt": "2eb32ce1c5fd1ffec94070be84252419ec848329d9adde9c2708867882fbce5f",
    "ocr/test.txt": "4dd8caf3ab6ade73bd376c7d14c6ca49b6eacfb1bd321e22c40714ae4a98d4dc",
    "pickscore/train.txt": "2f425adcbb9a6d0feee7c6c448e1cb83a1f71deca9434b803907e2578eca837f",
    "pickscore/test.txt": "d75c025fa451866e70f7e36243f7cdd93095523cb51f5f9651f2ce3236d20262",
    "pickscore_sfw/train.txt": "edb46f78d7d93df0bafb30568074463822312ee339200f627195ccb2ff1d2f7a",
    "pickscore_sfw/test.txt": "d839050acb06aa045e399e76a81e4ade9a55fc743dc0e22e7b3eaeaca5c19107",
    "geneval/train_metadata.jsonl": "34ff787e05efab6fb0c54742f5357d7a850360835818e401a4e55de77f8c9923",
    "geneval/test_metadata.jsonl": "cec4b24b9fee7bac21c8f787054ecc8dc9ff831674037713a4cd35e0f0a74a28",
}

DERIVED_FILES = {
    "pickscore_sfw_trainval_seed20260519/train.txt": "4c8891a194949433480096a49c6f2584d6d6b8aa52674866472585164eb1fc49",
    "pickscore_sfw_trainval_seed20260519/validation.txt": "2e8e784d2f55a595dba8ea86d1526a42a9d4e5e002a7a2390e586add2d1c1831",
    "pickscore_sfw_trainval_seed20260519/test.txt": "d839050acb06aa045e399e76a81e4ade9a55fc743dc0e22e7b3eaeaca5c19107",
    "pickscore_sfw_trainval_seed20260519/validation_indices_from_original_train.txt": "33e7b28fd9e63112f21381caf1b56d6ccd32e204b72c32964d5c8fca7ed915dd",
    "splits/ocr_validation_indices.txt": "8eb17dc5fd9e7b2f7d170cde0b99141d24f95165dc8dbde1306fb05f742350d6",
    "splits/ocr_tuning_indices.txt": "80186df225194532d2bb7d3b329e2023cc8c61830376cdf9c8698e253cf0702e",
    "splits/ocr_test_indices.txt": "91ced2cdffcdac7590119580b95df2a54c03877bd919459c963f4169daf27596",
    "splits/geneval_validation_indices.txt": "b30225dab7fd0338ea4fdc8902dbfe91b0bf1a318d15c1b7683d536ebb00c735",
    "splits/geneval_tuning_indices.txt": "b30225dab7fd0338ea4fdc8902dbfe91b0bf1a318d15c1b7683d536ebb00c735",
    "splits/geneval_test_indices.txt": "d749d37b6b2eadef6d9afc9dbb9be6ed63f739d839e5575352417fe121776d51",
    "nft/ocr/train.txt": "2eb32ce1c5fd1ffec94070be84252419ec848329d9adde9c2708867882fbce5f",
    "nft/ocr/test.txt": "5684e808dd59f11b753753b76281c6acd31db589640af4e96969ff8d20dd92ec",
    "nft/pickscore/train.txt": "4c8891a194949433480096a49c6f2584d6d6b8aa52674866472585164eb1fc49",
    "nft/pickscore/test.txt": "880b84b8c82ee7da2d63db766acefd53bc8cc6e2bccaf8e36af133fb7b51c17b",
}

PICKSCORE_SPLIT_SEED = 20260519
PICKSCORE_VALIDATION_SIZE = 256
INDEX_SPLIT_SEED = 20260831
NFT_DUMMY_TEST_PROMPTS = 16


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_lines(path: Path, lines) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def read_lines(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def copy_sources(flow_grpo_root: Path, data: Path) -> None:
    for relative in SOURCE_FILES:
        source = flow_grpo_root / "dataset" / relative
        if not source.exists():
            raise FileNotFoundError(f"Missing {source}; is --flow-grpo-root a Flow-GRPO checkout?")
        target = data / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def pickscore_train_validation(data: Path) -> None:
    """Hold 256 random training prompts out of training for checkpoint selection."""
    source = read_lines(data / "pickscore_sfw" / "train.txt")
    indices = sorted(random.Random(PICKSCORE_SPLIT_SEED).sample(range(len(source)), PICKSCORE_VALIDATION_SIZE))
    held_out = set(indices)
    out = data / "pickscore_sfw_trainval_seed20260519"
    write_lines(out / "validation.txt", [source[i] for i in indices])
    write_lines(out / "train.txt", [line for i, line in enumerate(source) if i not in held_out])
    write_lines(out / "validation_indices_from_original_train.txt", indices)
    shutil.copyfile(data / "pickscore_sfw" / "test.txt", out / "test.txt")


def index_splits(data: Path, name: str, source: Path, validation_size: int, tuning_size: int) -> None:
    """Split a public test set into validation (with a nested tuning subset) and test."""
    count = sum(bool(line.strip()) for line in source.read_text(encoding="utf-8").splitlines())
    rng = random.Random(INDEX_SPLIT_SEED + sum(name.encode("utf-8")))
    validation = sorted(rng.sample(range(count), validation_size))
    held_out = set(validation)
    out = data / "splits"
    write_lines(out / f"{name}_validation_indices.txt", validation)
    write_lines(out / f"{name}_tuning_indices.txt", validation[:tuning_size])
    write_lines(out / f"{name}_test_indices.txt", [i for i in range(count) if i not in held_out])


def nft_prompts(data: Path) -> None:
    """DiffusionNFT reads <dir>/train.txt and evaluates once on <dir>/test.txt at
    epoch 0; that file holds the first 16 training prompts, never held-out ones."""
    for task, train in (
        ("ocr", data / "ocr" / "train.txt"),
        ("pickscore", data / "pickscore_sfw_trainval_seed20260519" / "train.txt"),
    ):
        out = data / "nft" / task
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(train, out / "train.txt")
        write_lines(out / "test.txt", read_lines(train)[:NFT_DUMMY_TEST_PROMPTS])


def verify(data: Path, expected: dict[str, str]) -> list[str]:
    return [relative for relative, digest in expected.items() if sha256(data / relative) != digest]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flow-grpo-root", type=Path, help="Flow-GRPO checkout to copy prompt files from")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()

    data = args.data_dir.resolve()
    if args.flow_grpo_root is not None:
        copy_sources(args.flow_grpo_root.resolve(), data)
    bad = verify(data, SOURCE_FILES)
    if bad:
        sys.exit("Prompt files differ from the expected versions: " + ", ".join(bad))

    pickscore_train_validation(data)
    index_splits(data, "ocr", data / "ocr" / "test.txt", validation_size=256, tuning_size=64)
    index_splits(data, "geneval", data / "geneval" / "test_metadata.jsonl", validation_size=64, tuning_size=64)
    nft_prompts(data)

    bad = verify(data, DERIVED_FILES)
    if bad:
        sys.exit("Derived splits differ from the expected versions: " + ", ".join(bad))
    print(f"Prepared {len(SOURCE_FILES)} prompt files and {len(DERIVED_FILES)} derived files in {data}")


if __name__ == "__main__":
    main()
