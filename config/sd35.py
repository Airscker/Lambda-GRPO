"""Configurations for the tiny-SD3 experiments and the single-GPU SD3.5 runs.

Usage (from the repository root):

    python scripts/train_sd3.py --config config/sd35.py:<name>

Any field can be overridden on the command line, e.g. ``--config.seed=43``.

Tiny-SD3 law audit (JPEG-compressibility reward):
    tiny_sd3_audit_baseline        RatioNorm with path-variance diagnostics
    tiny_sd3_audit_zclip           + lambda-z clipping
Tiny-SD3 stress test (primal-dual lambda budget):
    tiny_sd3_stress_rationorm      RatioNorm under a stressed schedule
    tiny_sd3_stress_dual_tau008    + primal-dual budget, tau = 0.08
    tiny_sd3_stress_dual_tau010    + primal-dual budget, tau = 0.10
SD3.5 Medium, single GPU, original single-run settings:
    ocr_rationorm, ocr_lambda, ocr_dual_tau010, ocr_dual_smooth_tau001
    pickscore_rationorm, pickscore_lambda
    geneval_rationorm, geneval_lambda
LambdaNorm-T with the primal-dual budget (target-variance grid, OCR):
    ocr_lambdanorm_dual_nu001, ocr_lambdanorm_dual_nu0025,
    ocr_lambdanorm_dual_nu004, ocr_lambdanorm_dual_nu009,
    ocr_lambdanorm_dual_nu004_scoreweight

The multi-seed campaign, its matched ablation and the FLUX runs are defined in
``config/campaign.py`` on top of the builders below.
"""

import importlib.util
import math
import os


def _load(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"lambda_grpo_config_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load("base")

SD35_MODEL = os.environ.get("SD35_MODEL", "stabilityai/stable-diffusion-3.5-medium")
TINY_SD3_MODEL = "hf-internal-testing/tiny-sd3-pipe"


def dataset_dir(name):
    return os.path.join(os.getcwd(), "dataset", name)


def _named(config, name):
    config.run_name = name
    config.save_dir = os.path.join("logs", name)
    return config


def _set_clip(config, radius):
    config.train.clip_range = radius
    return config


# --------------------------------------------------------------------------
# Tiny-SD3 law audit and stress test
# --------------------------------------------------------------------------


def _tiny_sd3():
    config = base.get_config()
    config.pretrained.model = TINY_SD3_MODEL
    config.dataset = dataset_dir("pickscore")
    config.prompt_fn = "general_ocr"
    config.reward_fn = {"jpeg_compressibility": 1}
    config.resolution = 64
    config.num_epochs = 50
    config.save_freq = 0
    config.eval_freq = 0

    config.sample.num_steps = 8
    config.sample.eval_num_steps = 8
    config.sample.train_batch_size = 8
    config.sample.num_image_per_prompt = 4
    config.sample.num_batches_per_epoch = 4
    config.sample.test_batch_size = 4
    config.sample.global_std = False
    config.sample.same_latent = False

    config.train.batch_size = 8
    config.train.gradient_accumulation_steps = 1
    config.train.num_inner_epochs = 5
    config.train.learning_rate = 5e-4
    config.train.timestep_fraction = 1.0
    config.train.beta = 0.0
    config.train.ema = False
    _set_clip(config, 1e-4)

    config.rationorm = True
    config.phase0.enabled = True
    return config


def _enable_z_clip(config, z_clip=2.0):
    config.lambda_control.enabled = True
    config.lambda_control.z_clip_enabled = True
    config.lambda_control.z_clip = z_clip
    return config


def _stress(config):
    # Larger learning rate and more reuse passes make the ratio pathology visible.
    config.train.learning_rate = 2e-3
    config.train.num_inner_epochs = 10
    return config


def _enable_dual(config, tau, late_start_step=5):
    config.lambda_control.enabled = True
    config.lambda_control.dual_enabled = True
    config.lambda_control.budget_tau = tau
    config.lambda_control.late_start_step = late_start_step
    config.lambda_control.dual_lr = 0.01
    config.lambda_control.dual_beta_init = 0.0
    config.lambda_control.dual_beta_max = 10.0
    return config


def tiny_sd3_audit_baseline():
    return _named(_tiny_sd3(), "tiny_sd3_audit_baseline")


def tiny_sd3_audit_zclip():
    return _named(_enable_z_clip(_tiny_sd3()), "tiny_sd3_audit_zclip")


def tiny_sd3_stress_rationorm():
    return _named(_stress(_tiny_sd3()), "tiny_sd3_stress_rationorm")


def tiny_sd3_stress_dual_tau008():
    config = _enable_dual(_stress(_tiny_sd3()), tau=0.08)
    return _named(config, "tiny_sd3_stress_dual_tau008")


def tiny_sd3_stress_dual_tau010():
    config = _enable_dual(_stress(_tiny_sd3()), tau=0.10)
    return _named(config, "tiny_sd3_stress_dual_tau010")


# --------------------------------------------------------------------------
# SD3.5 Medium, one GPU
# --------------------------------------------------------------------------


def sd35_task(task):
    """Settings shared by every SD3.5 run of a reward task (RatioNorm defaults)."""
    config = base.get_config()
    config.pretrained.model = SD35_MODEL
    config.use_lora = True
    config.resolution = 512
    config.per_prompt_stat_tracking = True

    config.sample.num_steps = 10
    config.sample.eval_num_steps = 10
    config.sample.train_batch_size = 4
    config.sample.num_image_per_prompt = 4
    config.sample.num_batches_per_epoch = 2
    config.sample.test_batch_size = 2
    config.sample.global_std = False
    config.sample.same_latent = False

    config.train.batch_size = 4
    config.train.gradient_accumulation_steps = 1
    config.train.num_inner_epochs = 5
    config.train.timestep_fraction = 1.0
    config.train.beta = 0.0
    config.train.ema = False

    config.num_epochs = 20
    config.save_freq = 0
    config.eval_freq = 0
    config.phase0.enabled = True
    config.rationorm = True

    if task == "ocr":
        config.dataset = dataset_dir("ocr")
        config.prompt_fn = "general_ocr"
        # PickScore is logged with weight 0 to monitor image quality.
        config.reward_fn = {"ocr": 1.0, "pickscore": 0.0}
        config.train.learning_rate = 1e-4
        _set_clip(config, 2e-6)
    elif task == "pickscore":
        config.dataset = dataset_dir("pickscore_sfw")
        config.prompt_fn = "general_ocr"
        config.reward_fn = {"pickscore": 1.0}
        config.train.learning_rate = 3e-4
        _set_clip(config, 4e-6)
    elif task == "geneval":
        config.dataset = dataset_dir("geneval")
        config.prompt_fn = "geneval"
        config.reward_fn = {"geneval": 1.0, "pickscore": 0.0}
        config.train.learning_rate = 1e-4
        _set_clip(config, 2e-6)
    else:
        raise ValueError(f"Unknown task: {task}")
    return config


def update_budget(config, max_train_steps=480, save_steps=40, num_epochs=240):
    """Stop after max_train_steps optimizer updates and checkpoint every save_steps."""
    config.max_train_steps = max_train_steps
    # Safety cap only: epochs whose advantages are all zero do not update, so
    # sparse rewards may need many more epochs than max_train_steps / reuse.
    config.num_epochs = num_epochs
    config.save_freq = 0
    config.save_steps = save_steps
    config.eval_freq = 0
    return config


def apply_lambda_controlled_grpo(config, epsilon, ess_retention, adaptive=False, late_start_step=5):
    """LambdaNorm-T with damp-only lambda-gradient weighting.

    The two policy choices fix every scale of the method:
        nu  = epsilon ** 2                       (target log-ratio variance)
        tau = -log(q) / |K_late|                 (path-variance budget)
    with K_late the sampler steps late_start_step, ..., num_steps - 1.
    """
    config.rationorm = False
    lc = config.lambda_control
    lc.enabled = True
    lc.z_clip_enabled = False
    lc.norm_enabled = True
    lc.norm_mode = "target_var_adaptive" if adaptive else "target_var"
    lc.use_score_scale_weight = False
    lc.dual_enabled = False
    lc.late_start_step = late_start_step
    late_count = config.sample.num_steps - late_start_step
    lc.target_logratio_var = epsilon ** 2
    lc.budget_tau = -math.log(ess_retention) / late_count
    lc.use_lambda_gradient_weight = True
    _set_clip(config, epsilon)
    return config


def ocr_rationorm():
    return _named(update_budget(sd35_task("ocr")), "sd35_ocr_rationorm")


def ocr_lambda():
    config = apply_lambda_controlled_grpo(sd35_task("ocr"), epsilon=0.2, ess_retention=0.95)
    config = update_budget(config, save_steps=20, num_epochs=100000)
    return _named(config, "sd35_ocr_lambda")


def ocr_dual_tau010():
    """Primal-dual baseline: RatioNorm + beta * (Lambda_late - tau)."""
    config = _enable_dual(sd35_task("ocr"), tau=0.10)
    return _named(update_budget(config), "sd35_ocr_dual_tau010")


def ocr_dual_smooth_tau001():
    """Primal-dual baseline with the smoothed hinge and EMA multiplier update."""
    config = _enable_dual(sd35_task("ocr"), tau=0.01)
    config.lambda_control.dual_smooth_barrier = True
    config.lambda_control.dual_barrier_alpha = 50.0
    config.lambda_control.dual_ema_gamma = 0.05
    config.lambda_control.dual_slack = 0.0025
    return _named(update_budget(config), "sd35_ocr_dual_smooth_tau001")


def pickscore_rationorm():
    return _named(update_budget(sd35_task("pickscore")), "sd35_pickscore_rationorm")


def pickscore_lambda():
    config = apply_lambda_controlled_grpo(
        sd35_task("pickscore"), epsilon=0.1, ess_retention=0.99, adaptive=True
    )
    config.train.learning_rate = 1e-4
    config.train.num_inner_epochs = 3
    return _named(update_budget(config), "sd35_pickscore_lambda")


def geneval_rationorm():
    return _named(update_budget(sd35_task("geneval")), "sd35_geneval_rationorm")


def geneval_lambda():
    config = apply_lambda_controlled_grpo(
        sd35_task("geneval"), epsilon=0.1, ess_retention=0.99, adaptive=True
    )
    config.train.num_inner_epochs = 3
    config.lambda_control.reuse_stop_enabled = True
    config = update_budget(config, num_epochs=100000)
    return _named(config, "sd35_geneval_lambda")


# LambdaNorm-T combined with the primal-dual budget, varying the target
# variance nu around the clipping-derived value 0.04.


def _ocr_lambdanorm_dual(target_var):
    config = _enable_dual(sd35_task("ocr"), tau=0.10)
    config.rationorm = False
    config.lambda_control.norm_enabled = True
    config.lambda_control.norm_mode = "target_var"
    config.lambda_control.target_logratio_var = target_var
    return config


def ocr_lambdanorm_dual_nu001():
    return _named(_ocr_lambdanorm_dual(0.01), "sd35_ocr_lambdanorm_dual_nu001")


def ocr_lambdanorm_dual_nu0025():
    return _named(_ocr_lambdanorm_dual(0.025), "sd35_ocr_lambdanorm_dual_nu0025")


def ocr_lambdanorm_dual_nu004():
    return _named(_ocr_lambdanorm_dual(0.04), "sd35_ocr_lambdanorm_dual_nu004")


def ocr_lambdanorm_dual_nu009():
    return _named(_ocr_lambdanorm_dual(0.09), "sd35_ocr_lambdanorm_dual_nu009")


def ocr_lambdanorm_dual_nu004_scoreweight():
    config = _ocr_lambdanorm_dual(0.04)
    config.lambda_control.use_score_scale_weight = True
    config.lambda_control.step_std_ref = 0.1
    config.lambda_control.score_weight_min = 0.5
    config.lambda_control.score_weight_max = 2.0
    return _named(config, "sd35_ocr_lambdanorm_dual_nu004_scoreweight")


CONFIGS = {
    fn.__name__: fn
    for fn in (
        tiny_sd3_audit_baseline,
        tiny_sd3_audit_zclip,
        tiny_sd3_stress_rationorm,
        tiny_sd3_stress_dual_tau008,
        tiny_sd3_stress_dual_tau010,
        ocr_rationorm,
        ocr_lambda,
        ocr_dual_tau010,
        ocr_dual_smooth_tau001,
        pickscore_rationorm,
        pickscore_lambda,
        geneval_rationorm,
        geneval_lambda,
        ocr_lambdanorm_dual_nu001,
        ocr_lambdanorm_dual_nu0025,
        ocr_lambdanorm_dual_nu004,
        ocr_lambdanorm_dual_nu009,
        ocr_lambdanorm_dual_nu004_scoreweight,
    )
}


def get_config(name):
    if name not in CONFIGS:
        raise ValueError(f"Unknown config {name!r}; choose from {sorted(CONFIGS)}")
    return CONFIGS[name]()
