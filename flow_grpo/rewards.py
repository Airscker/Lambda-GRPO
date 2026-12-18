"""Reward functions used in the experiments.

``multi_score`` combines named rewards with weights, e.g. ``{"ocr": 1.0}``.
Available rewards: ``jpeg_compressibility`` (tiny-SD3 law audit), ``pickscore``,
``ocr`` and ``geneval`` (requires the GenEval reward server, see README).
"""

import io
import os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image


def _to_uint8_nhwc(images):
    if isinstance(images, torch.Tensor):
        images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
    return images


def jpeg_incompressibility():
    def _fn(images, prompts, metadata):
        images = _to_uint8_nhwc(images)
        images = [Image.fromarray(image) for image in images]
        buffers = [io.BytesIO() for _ in images]
        for image, buffer in zip(images, buffers):
            image.save(buffer, format="JPEG", quality=95)
        sizes = [buffer.tell() / 1000 for buffer in buffers]
        return np.array(sizes), {}

    return _fn


def jpeg_compressibility():
    jpeg_fn = jpeg_incompressibility()

    def _fn(images, prompts, metadata):
        rew, meta = jpeg_fn(images, prompts, metadata)
        return -rew / 500, meta

    return _fn


def pickscore_score(device):
    from flow_grpo.pickscore_scorer import PickScoreScorer

    scorer = PickScoreScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = [Image.fromarray(image) for image in _to_uint8_nhwc(images)]
        scores = scorer(prompts, images)
        return scores, {}

    return _fn


def ocr_score(device):
    from flow_grpo.ocr import OcrScorer

    scorer = OcrScorer()

    def _fn(images, prompts, metadata):
        scores = scorer(_to_uint8_nhwc(images), prompts)
        return scores, {}

    return _fn


def geneval_score(device):
    """Submit images to the GenEval reward server and return its scores.

    The server address defaults to ``http://127.0.0.1:18085`` and can be changed
    with the ``GENEVAL_REWARD_URL`` environment variable.
    """
    import pickle
    from io import BytesIO

    import requests
    from requests.adapters import HTTPAdapter, Retry

    batch_size = 64
    url = os.environ.get("GENEVAL_REWARD_URL", "http://127.0.0.1:18085")
    sess = requests.Session()
    retries = Retry(
        total=1000, backoff_factor=1, status_forcelist=[500], allowed_methods=False
    )
    sess.mount("http://", HTTPAdapter(max_retries=retries))

    def _fn(images, prompts, metadatas, only_strict):
        del prompts
        images = _to_uint8_nhwc(images)
        images_batched = np.array_split(images, np.ceil(len(images) / batch_size))
        metadatas_batched = np.array_split(metadatas, np.ceil(len(metadatas) / batch_size))
        all_scores = []
        all_rewards = []
        all_strict_rewards = []
        all_group_strict_rewards = []
        all_group_rewards = []
        for image_batch, metadata_batched in zip(images_batched, metadatas_batched):
            jpeg_images = []
            for image in image_batch:
                img = Image.fromarray(image)
                buffer = BytesIO()
                img.save(buffer, format="JPEG")
                jpeg_images.append(buffer.getvalue())

            data = {
                "images": jpeg_images,
                "meta_datas": list(metadata_batched),
                "only_strict": only_strict,
            }
            response = sess.post(url, data=pickle.dumps(data), timeout=120)
            response_data = pickle.loads(response.content)

            all_scores += response_data["scores"]
            all_rewards += response_data["rewards"]
            all_strict_rewards += response_data["strict_rewards"]
            all_group_strict_rewards.append(response_data["group_strict_rewards"])
            all_group_rewards.append(response_data["group_rewards"])

        all_group_strict_rewards_dict = defaultdict(list)
        all_group_rewards_dict = defaultdict(list)
        for current_dict in all_group_strict_rewards:
            for key, value in current_dict.items():
                all_group_strict_rewards_dict[key].extend(value)
        for current_dict in all_group_rewards:
            for key, value in current_dict.items():
                all_group_rewards_dict[key].extend(value)

        return (
            all_scores,
            all_rewards,
            all_strict_rewards,
            dict(all_group_rewards_dict),
            dict(all_group_strict_rewards_dict),
        )

    return _fn


def multi_score(device, score_dict):
    score_functions = {
        "ocr": ocr_score,
        "pickscore": pickscore_score,
        "jpeg_compressibility": jpeg_compressibility,
        "geneval": geneval_score,
    }
    score_fns = {}
    for score_name in score_dict:
        factory = score_functions[score_name]
        score_fns[score_name] = (
            factory(device) if "device" in factory.__code__.co_varnames else factory()
        )

    # only_strict only affects GenEval: training needs the strict reward only.
    def _fn(images, prompts, metadata, ref_images=None, only_strict=True):
        total_scores = []
        score_details = {}

        for score_name, weight in score_dict.items():
            if score_name == "geneval":
                scores, rewards, strict_rewards, group_rewards, group_strict_rewards = score_fns[
                    score_name
                ](images, prompts, metadata, only_strict)
                score_details["accuracy"] = rewards
                score_details["strict_accuracy"] = strict_rewards
                for key, value in group_strict_rewards.items():
                    score_details[f"{key}_strict_accuracy"] = value
                for key, value in group_rewards.items():
                    score_details[f"{key}_accuracy"] = value
            else:
                scores, _ = score_fns[score_name](images, prompts, metadata)
            score_details[score_name] = scores
            weighted_scores = [weight * score for score in scores]

            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [total + weighted for total, weighted in zip(total_scores, weighted_scores)]

        score_details["avg"] = total_scores
        return score_details, {}

    return _fn
