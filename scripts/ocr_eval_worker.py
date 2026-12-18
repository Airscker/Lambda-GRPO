#!/usr/bin/env python3
"""CPU-only raw PaddleOCR worker for offline checkpoint evaluation."""

from __future__ import annotations

import argparse
import fcntl
import os
from multiprocessing.connection import Listener
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", required=True)
    parser.add_argument("--authkey", required=True)
    parser.add_argument("--cache-root", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("The offline OCR worker must not see a CUDA device")

    from paddleocr import PaddleOCR

    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    with (cache_root / ".predictor_init.lock").open("w", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        ocr = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            use_gpu=False,
            show_log=False,
            det_model_dir=str(cache_root / "det"),
            rec_model_dir=str(cache_root / "rec"),
            cls_model_dir=str(cache_root / "cls"),
        )
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    listener = Listener(args.address, family="AF_UNIX", authkey=args.authkey.encode("ascii"))
    connection = listener.accept()
    try:
        while True:
            request = connection.recv()
            if request[0] == "close":
                break
            _, image = request
            try:
                connection.send(("ok", ocr.ocr(image, cls=False)))
            except Exception as exc:
                connection.send(("error", repr(exc)))
    finally:
        connection.close()
        listener.close()
        if os.path.exists(args.address):
            os.unlink(args.address)


if __name__ == "__main__":
    main()
