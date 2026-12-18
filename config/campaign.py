"""Campaign configurations addressed by run name (one GPU per run).

Run names have the form

    BACKBONE-TASK-METHOD-BUDGET[-lrLR][-reuseN][-clipC][-seedS]

    BACKBONE  sd35 | flux
    TASK      pickscore | ocr | geneval
    METHOD    flow            Flow-GRPO (averaged ratio, no normalization)
              rationorm       GRPO-Guard RatioNorm
              lambda          lambda-Controlled GRPO (calibrated ratio + damping)
              lambdacore      ablation: centered ratio, no damping
              lambdacoredamp  ablation: centered ratio, damping
              lambdanorm      ablation: calibrated ratio, no damping
              lambdastop      lambda + budget enforced on each sampled batch
    BUDGET    smoke (20 updates, checkpoint every 10)
              tune  (80 updates, checkpoint every 20)
              full  (480 updates, checkpoint every 20)
    options   lr (learning rate), reuse (passes per sampled batch),
              clip (PPO clip radius), seed (default 42)

Examples:

    python scripts/train_sd3.py --config config/campaign.py:sd35-ocr-lambda-full-lr0.00005-seed43
    python scripts/train_flux.py --config config/campaign.py:flux-pickscore-rationorm-full-lr0.0003

Outputs go to ``$CAMPAIGN_DIR/<run name>`` (default ``logs/campaign``).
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
flux = _load("flux")

CAMPAIGN_DIR = os.path.abspath(os.environ.get("CAMPAIGN_DIR", os.path.join("logs", "campaign")))

# (max optimizer updates, checkpoint cadence in updates)
BUDGETS = {
    "smoke": (20, 10),
    "tune": (80, 20),
    "full": (480, 20),
}
LAMBDA_FAMILY = {"lambda", "lambdacore", "lambdacoredamp", "lambdanorm", "lambdastop"}
METHODS = {"flow", "rationorm"} | LAMBDA_FAMILY
# Stop a run after this many consecutive epochs whose groups all have zero advantage.
ZERO_ADVANTAGE_STALL_EPOCHS = 50


def _sd35_base(task, method):
    if task == "pickscore":
        if method == "lambda":
            return sd35.pickscore_lambda()
        return sd35.pickscore_rationorm()
    if task == "ocr":
        if method == "lambda":
            return sd35.ocr_lambda()
        return sd35.ocr_rationorm()
    if task == "geneval":
        if method == "lambda":
            return sd35.geneval_lambda()
        return sd35.geneval_rationorm()
    raise ValueError(f"Unknown task: {task}")


def _flux_base(task, method):
    if task == "pickscore":
        return flux.pickscore_lambda() if method == "lambda" else flux.pickscore_rationorm()
    if task == "ocr":
        return flux.ocr_lambda() if method == "lambda" else flux.ocr_rationorm()
    if task == "geneval":
        return flux.geneval_lambda() if method == "lambda" else flux.geneval_rationorm()
    raise ValueError(f"Unknown task: {task}")


def _disable_lambda(config):
    lc = config.lambda_control
    lc.enabled = False
    lc.z_clip_enabled = False
    lc.norm_enabled = False
    lc.dual_enabled = False
    lc.use_lambda_gradient_weight = False
    lc.reuse_stop_enabled = False


def parse(name):
    parts = name.split("-")
    if len(parts) < 4:
        raise ValueError("Expected BACKBONE-TASK-METHOD-BUDGET[-lrLR][-reuseN][-clipC][-seedS]")
    backbone, task, method, budget = parts[:4]
    if backbone not in {"sd35", "flux"}:
        raise ValueError(f"Unknown backbone: {backbone}")
    if task not in {"pickscore", "ocr", "geneval"}:
        raise ValueError(f"Unknown task: {task}")
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if budget not in BUDGETS:
        raise ValueError(f"Unknown budget: {budget}")

    options = {"learning_rate": None, "reuse": None, "clip_range": None, "seed": 42}
    for option in parts[4:]:
        if option.startswith("lr"):
            options["learning_rate"] = float(option[2:])
        elif option.startswith("reuse"):
            options["reuse"] = int(option[5:])
        elif option.startswith("clip"):
            options["clip_range"] = float(option[4:])
        elif option.startswith("seed"):
            options["seed"] = int(option[4:])
        else:
            raise ValueError(f"Unknown campaign option: {option}")
    return backbone, task, method, budget, options


def get_config(name):
    backbone, task, method, budget, options = parse(name)
    # Every lambda-family method starts from the full method and changes one component.
    source_method = "lambda" if method in LAMBDA_FAMILY else "rationorm"
    if backbone == "sd35":
        config = _sd35_base(task, source_method)
    else:
        config = _flux_base(task, source_method)

    if task == "pickscore":
        # Keep the 256 checkpoint-selection prompts out of every training run.
        config.dataset = sd35.dataset_dir("pickscore_sfw_trainval_seed20260519")

    if method == "flow":
        config.rationorm = False
        _disable_lambda(config)
    elif method == "rationorm":
        config.rationorm = True
        _disable_lambda(config)
    else:
        config.rationorm = False
        config.lambda_control.enabled = True
        config.lambda_control.norm_enabled = True
        if method in {"lambdacore", "lambdacoredamp"}:
            # exp(log_ratio + lambda_center / 2): analytic centering without
            # the target-variance calibration.
            config.lambda_control.norm_mode = "center"
        if method in {"lambdacore", "lambdanorm"}:
            config.lambda_control.use_lambda_gradient_weight = False
        if method == "lambdastop":
            config.lambda_control.reuse_stop_enabled = True

    steps, save_steps = BUDGETS[budget]
    config.max_train_steps = steps
    config.num_epochs = 100000
    config.save_freq = 0
    config.save_steps = save_steps
    config.eval_freq = 0
    config.seed = options["seed"]
    config.zero_advantage_stall_epochs = ZERO_ADVANTAGE_STALL_EPOCHS
    # bf16 has the exponent range needed for the low-variance calibrated ratios.
    config.mixed_precision = "bf16"
    if backbone == "flux":
        config.activation_checkpointing = True
    config.use_wandb = False
    config.deterministic_algorithms = True
    config.force_math_sdp = False

    if options["learning_rate"] is not None:
        config.train.learning_rate = options["learning_rate"]
    if options["reuse"] is not None:
        config.train.num_inner_epochs = options["reuse"]
    if options["clip_range"] is not None:
        config.train.clip_range = options["clip_range"]

    config.run_name = name
    config.logdir = os.path.join(CAMPAIGN_DIR, "runtime")
    config.save_dir = os.path.join(CAMPAIGN_DIR, name)
    return config
