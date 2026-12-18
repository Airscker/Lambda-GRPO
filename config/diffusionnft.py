"""DiffusionNFT under the SD3.5 campaign budget.

Run names: ``sd35-TASK-nft-BUDGET-lrLR[-seedS]`` with TASK in {pickscore, ocr}
and BUDGET in {smoke, full}. This file is read by DiffusionNFT's trainer
(``$NFT_ROOT/scripts/train_nft_sd3.py``), see ``scripts/diffusionnft/``.

Everything that defines the DiffusionNFT method keeps the upstream values of
its ``config/nft.py`` (commit cbb14f8): the negative-aware objective and its
``beta``, the old-policy decay schedule, CFG-free deterministic DPM2 rollouts,
global-std advantages, EMA weights in checkpoints, the KL term to the
reference model, fp16 arithmetic, rank-32 LoRA, and the number of optimizer
updates per epoch (1 for PickScore, 2 for OCR).

Only the scale follows the lambda-GRPO campaign: one GPU, SD3.5 Medium at
512 px, ten rollout steps, groups of four images per prompt, eight rollout
images per epoch, and the same training prompts. The full budget is 81 epochs
with a checkpoint every 4 epochs.
"""

import importlib.util
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if "NFT_ROOT" not in os.environ:
    raise RuntimeError("Set NFT_ROOT to the DiffusionNFT checkout")
_NFT_ROOT = Path(os.environ["NFT_ROOT"]).resolve()
_CAMPAIGN = Path(os.environ.get("CAMPAIGN_DIR", _ROOT / "logs" / "campaign")).resolve()
_SD35_MODEL = os.environ.get("SD35_MODEL", "stabilityai/stable-diffusion-3.5-medium")


def _load_upstream_base():
    # Upstream ``config/nft.py::_get_config`` searches for a batch size divisible
    # by its 24-image group and fails on one GPU, so the upstream method values
    # are set explicitly below, line for line, on top of the upstream base config.
    spec = importlib.util.spec_from_file_location("nft_upstream_base", _NFT_ROOT / "config" / "base.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_base = _load_upstream_base()

# epochs, checkpoint cadence in epochs
_BUDGETS = {"smoke": (3, 1), "full": (81, 4)}
_UPDATES_PER_EPOCH = {"pickscore": 1, "ocr": 2}  # upstream sd3_pickscore / sd3_ocr


def _parse(name):
    parts = name.split("-")
    backbone, task, method, budget = parts[:4]
    if backbone != "sd35" or method != "nft" or task not in _UPDATES_PER_EPOCH or budget not in _BUDGETS:
        raise ValueError(f"Unsupported DiffusionNFT run name: {name}")
    lr, seed = None, 42
    for option in parts[4:]:
        if option.startswith("lr"):
            lr = float(option[2:])
        elif option.startswith("seed"):
            seed = int(option[4:])
        else:
            raise ValueError(f"Unknown option {option} in {name}")
    if lr is None:
        raise ValueError(f"{name} must name a learning rate")
    return task, budget, lr, seed


def get_config(name):
    task, budget, lr, seed = _parse(name)
    updates = _UPDATES_PER_EPOCH[task]
    config = _base.get_config()
    # Upstream _get_config(base_model="sd3", ...) method values.
    config.base_model = "sd3"
    config.sample.num_steps = 10
    config.sample.eval_num_steps = 40
    config.resolution = 512
    config.train.beta = 0.0001
    config.sample.noise_level = 0.7
    config.prompt_fn = "general_ocr"
    config.reward_fn = {task: 1.0}
    config.decay_type = 1
    config.beta = 1.0
    config.train.adv_mode = "all"
    config.sample.guidance_scale = 1.0
    config.sample.deterministic = True
    config.sample.solver = "dpm2"
    if task == "ocr":  # upstream sd3_ocr overrides
        config.beta = 0.1
        config.decay_type = 2

    # Scale of the lambda-GRPO campaign.
    config.pretrained.model = _SD35_MODEL
    # dataset/nft/<task>: the campaign's training prompts; test.txt holds the
    # first 16 training prompts for DiffusionNFT's epoch-0 evaluation, so no
    # validation or test prompt is seen during training.
    config.dataset = str(_ROOT / "dataset" / "nft" / task)
    config.sample.num_image_per_prompt = 4
    config.sample.train_batch_size = 4
    config.sample.num_batches_per_epoch = 2
    config.train.batch_size = 4
    config.train.gradient_accumulation_steps = config.sample.num_batches_per_epoch // updates
    config.sample.test_batch_size = 16

    epochs, save_every = _BUDGETS[budget]
    config.num_epochs = epochs
    config.save_freq = save_every
    config.eval_freq = 10**9  # evaluate at epoch 0 only
    config.train.learning_rate = lr
    config.seed = seed

    config.run_name = name
    config.save_dir = str(_CAMPAIGN / name)
    config.logdir = str(_CAMPAIGN / "runtime_nft")
    return config
