import torch
import numpy as np
from Levenshtein import distance
from typing import List, Union, Tuple
from PIL import Image
import os
import fcntl
import atexit
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from multiprocessing.connection import Client


def _local_paddle_ocr(use_gpu: bool):
    from paddleocr import PaddleOCR

    cache_root = os.environ.get(
        "FLOW_GRPO_OCR_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "flow_grpo", "paddleocr"),
    )
    # Paddle's native predictor initialization can segfault when several
    # independent training jobs construct it simultaneously.  Serialize only
    # construction; scoring remains concurrent after every predictor is ready.
    os.makedirs(cache_root, exist_ok=True)
    lock_path = os.path.join(cache_root, ".predictor_init.lock")
    with open(lock_path, "w", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        scorer = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            use_gpu=use_gpu,
            show_log=False,
            det_model_dir=os.path.join(cache_root, "det"),
            rec_model_dir=os.path.join(cache_root, "rec"),
            cls_model_dir=os.path.join(cache_root, "cls"),
        )
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return scorer

class _InProcessOcrScorer:
    def __init__(self, use_gpu: bool = False):
        """
        OCR reward calculator
        :param use_gpu: Whether to use GPU acceleration for PaddleOCR
        """
        self.ocr = _local_paddle_ocr(use_gpu)

    @torch.no_grad()
    def __call__(self, 
                images: Union[List[Image.Image], List[np.ndarray]], 
                prompts: List[str]) -> torch.Tensor:
        """
        Calculate OCR reward
        :param images: List of input images (PIL or numpy format)
        :param prompts: Corresponding target text list
        :return: Reward tensor (CPU)
        """
        prompts = [prompt.split('"')[1] for prompt in prompts]
        rewards = []
        # Ensure input lengths are consistent
        assert len(images) == len(prompts), "Images and prompts must have the same length"
        for img, prompt in zip(images, prompts):
            # Convert image format
            if isinstance(img, Image.Image):
                img = np.array(img)
            
            try:
                # OCR recognition
                result = self.ocr.ocr(img, cls=False)
                # Extract recognized text (handle possible multi-line results)
                recognized_text = ''.join([res[1][0] if res[1][1] > 0 else '' for res in result[0]]) if result[0] else ''
                
                recognized_text = recognized_text.replace(' ', '').lower()
                prompt = prompt.replace(' ', '').lower()
                if prompt in recognized_text:
                    dist = 0
                else:
                    dist = distance(recognized_text, prompt)
                # Recognized many unrelated characters, only add one character penalty
                if dist > len(prompt):
                    dist = len(prompt)
                
            except Exception as e:
                # Error handling (e.g., OCR parsing failure)
                print(f"OCR processing failed: {str(e)}")
                dist = len(prompt)  # Maximum penalty
            reward = 1-dist/(len(prompt))
            rewards.append(reward)

        return rewards

class _SubprocessOcrScorer:
    """Run PaddleOCR in a CPU-only child when the parent owns a CUDA device.

    PaddlePaddle 2.6.2 can segfault during CPU predictor construction when a
    CUDA device is visible, even with ``use_gpu=False``.  A spawned worker with
    an empty CUDA visibility mask computes the same OCR reward while PyTorch
    training keeps the assigned GPU.
    """

    def __init__(self):
        self._lock = threading.Lock()
        socket_dir = os.environ.get("FLOW_GRPO_OCR_SOCKET_DIR", tempfile.gettempdir())
        self._address = os.path.join(
            socket_dir, f"flow_grpo_ocr_{os.getpid()}_{uuid.uuid4().hex}.sock"
        )
        self._authkey = uuid.uuid4().hex.encode("ascii")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        cache_root = env.get(
            "FLOW_GRPO_OCR_CACHE",
            os.path.join(os.path.expanduser("~"), ".cache", "flow_grpo", "paddleocr"),
        )
        os.makedirs(cache_root, exist_ok=True)
        worker_log_path = os.path.join(cache_root, f"worker_{os.getpid()}.log")
        self._worker_log = open(worker_log_path, "a", encoding="utf-8")
        self._process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "flow_grpo.ocr_worker",
                "--address",
                self._address,
                "--authkey",
                self._authkey.decode("ascii"),
            ],
            env=env,
            stdout=self._worker_log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 120.0
        self._connection = None
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"OCR worker exited during initialization; see {worker_log_path}"
                )
            if os.path.exists(self._address):
                try:
                    self._connection = Client(self._address, authkey=self._authkey)
                    break
                except (ConnectionError, OSError):
                    pass
            time.sleep(0.1)
        if self._connection is None:
            self.close()
            raise TimeoutError("Timed out waiting for the CPU-only OCR worker")
        atexit.register(self.close)

    def __call__(self, images, prompts):
        with self._lock:
            self._connection.send(("score", images, prompts))
            status, payload = self._connection.recv()
        if status != "ok":
            raise RuntimeError(f"OCR worker failed: {payload}")
        return payload

    def close(self):
        connection = getattr(self, "_connection", None)
        if connection is not None:
            try:
                connection.send(("close",))
            except (BrokenPipeError, EOFError, OSError):
                pass
            try:
                connection.close()
            except OSError:
                pass
            self._connection = None
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
            self._process = None
        if os.path.exists(getattr(self, "_address", "")):
            try:
                os.unlink(self._address)
            except OSError:
                pass
        worker_log = getattr(self, "_worker_log", None)
        if worker_log is not None and not worker_log.closed:
            worker_log.close()


def _needs_cpu_worker(use_gpu: bool) -> bool:
    # CUDA is visible unless CUDA_VISIBLE_DEVICES is explicitly empty or -1.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return not use_gpu and visible not in ("", "-1")


class OcrScorer:
    def __init__(self, use_gpu: bool = False):
        self._impl = (
            _SubprocessOcrScorer()
            if _needs_cpu_worker(use_gpu)
            else _InProcessOcrScorer(use_gpu=use_gpu)
        )

    def __call__(self, images, prompts):
        return self._impl(images, prompts)
