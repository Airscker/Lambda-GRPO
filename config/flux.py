"""Configurations for the FLUX.1-dev runs (one GPU per run).

Usage (from the repository root):

    python scripts/train_flux.py --config config/flux.py:<name>

Names: {pickscore,ocr,geneval}_{rationorm,lambda}.

The FLUX runs mirror the SD3.5 single-GPU protocol (ten sampler steps, noise
level 0.7, groups of four images, two sampled batches per epoch). PickScore
trains every sampler step and uses the train/validation prompt split; OCR and
GenEval train a randomly placed window of two of the ten steps per trajectory
(Flow-GRPO-Fast). The campaign in ``config/campaign.py`` builds on these.
"""

import importlib.util
import os


def _load(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"lambda_grpo_config_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sd35 = _load("sd35")

FLUX_MODEL = os.environ.get("FLUX_MODEL", "black-forest-labs/FLUX.1-dev")


def flux_task(task):
    """Settings shared by every FLUX run of a reward task (RatioNorm defaults)."""
    config = sd35.sd35_task(task)
    config.pretrained.model = FLUX_MODEL
    config.mixed_precision = "bf16"
    config.sample.guidance_scale = 4.5
    config.sample.eval_guidance_scale = 4.5
    config.sample.noise_level = 0.7
    config.sample.sde_type = "sde"
    config.sample.sde_window_range = (0, config.sample.num_steps)
    if task == "pickscore":
        # Full trajectory; checkpoint prompts are held out of training.
        config.dataset = sd35.dataset_dir("pickscore_sfw_trainval_seed20260519")
        config.sample.sde_window_size = config.sample.num_steps
    else:
        config.sample.sde_window_size = 2
    save_steps = 10 if task == "pickscore" else 40
    return sd35.update_budget(config, save_steps=save_steps)


def apply_lambda_controlled_grpo(config, epsilon, ess_retention):
    config = sd35.apply_lambda_controlled_grpo(config, epsilon, ess_retention)
    # FLUX runs always stop reusing a batch once its late-step lambda exceeds tau.
    config.lambda_control.reuse_stop_enabled = True
    return config


def _named(config, name):
    config.run_name = name
    config.save_dir = os.path.join("logs", name)
    return config


def pickscore_rationorm():
    return _named(flux_task("pickscore"), "flux_pickscore_rationorm")


def pickscore_lambda():
    config = apply_lambda_controlled_grpo(flux_task("pickscore"), epsilon=0.1, ess_retention=0.99)
    return _named(config, "flux_pickscore_lambda")


def ocr_rationorm():
    return _named(flux_task("ocr"), "flux_ocr_rationorm")


def ocr_lambda():
    config = apply_lambda_controlled_grpo(flux_task("ocr"), epsilon=0.2, ess_retention=0.95)
    return _named(config, "flux_ocr_lambda")


def geneval_rationorm():
    return _named(flux_task("geneval"), "flux_geneval_rationorm")


def geneval_lambda():
    config = apply_lambda_controlled_grpo(flux_task("geneval"), epsilon=0.1, ess_retention=0.99)
    return _named(config, "flux_geneval_lambda")


CONFIGS = {
    fn.__name__: fn
    for fn in (
        pickscore_rationorm,
        pickscore_lambda,
        ocr_rationorm,
        ocr_lambda,
        geneval_rationorm,
        geneval_lambda,
    )
}


def get_config(name):
    if name not in CONFIGS:
        raise ValueError(f"Unknown config {name!r}; choose from {sorted(CONFIGS)}")
    return CONFIGS[name]()
