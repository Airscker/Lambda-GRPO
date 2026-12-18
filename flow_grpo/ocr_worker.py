"""CPU-only PaddleOCR worker used by GPU training processes."""

from __future__ import annotations

import argparse
import os
from multiprocessing.connection import Listener


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", required=True)
    parser.add_argument("--authkey", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("OCR worker must start without a visible CUDA device")
    from flow_grpo.ocr import _InProcessOcrScorer

    scorer = _InProcessOcrScorer(use_gpu=False)
    listener = Listener(args.address, family="AF_UNIX", authkey=args.authkey.encode("ascii"))
    connection = listener.accept()
    try:
        while True:
            request = connection.recv()
            if request[0] == "close":
                break
            _, images, prompts = request
            try:
                connection.send(("ok", scorer(images, prompts)))
            except Exception as exc:
                connection.send(("error", repr(exc)))
    finally:
        connection.close()
        listener.close()
        if os.path.exists(args.address):
            os.unlink(args.address)


if __name__ == "__main__":
    main()
