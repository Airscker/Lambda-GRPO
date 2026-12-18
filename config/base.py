import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    ###### General ######
    # Run name used for logging and checkpoint saving; a timestamp is appended.
    config.run_name = ""
    config.num_epochs = 100000
    # Optimizer-update budget. When > 0, training stops after this many
    # optimizer updates instead of relying only on the epoch count.
    config.max_train_steps = 0
    # Random seed. A seed is an independent training run from a fresh random
    # initialization of the LoRA adapters.
    config.seed = 42
    # Top-level logging directory.
    config.logdir = "logs"
    # Number of epochs between checkpoints (used when save_steps == 0).
    config.save_freq = 20
    # Optimizer-update checkpoint cadence. When > 0, checkpoints are saved every
    # save_steps updates and save_freq is ignored.
    config.save_steps = 0
    # Number of epochs between in-training evaluations (0 disables them).
    config.eval_freq = 20
    config.num_checkpoint_limit = 5
    # Mixed precision: "fp16", "bf16" or "no".
    config.mixed_precision = "fp16"
    # Allow TF32 matmuls on Ampere GPUs.
    config.allow_tf32 = True
    # Use PyTorch deterministic algorithms (requires CUBLAS_WORKSPACE_CONFIG).
    config.deterministic_algorithms = False
    # Force the math scaled-dot-product attention kernel.
    config.force_math_sdp = False
    config.use_lora = True
    config.dataset = ""
    config.resolution = 768
    config.activation_checkpointing = False
    config.run_project = "lambda_grpo"
    # Optional Weights & Biases logging. Metrics are always written to
    # <save_dir>/<run_name>/metrics.jsonl.
    config.use_wandb = False
    # GRPO-Guard ratio normalization (RatioNorm).
    config.rationorm = False
    # SD3 trainer: stop a run after this many consecutive sampling epochs in
    # which every group has zero advantage (0 disables the rule). A stopped run
    # writes <save_dir>/stall.json.
    config.zero_advantage_stall_epochs = 0

    ###### Pretrained Model ######
    config.pretrained = pretrained = ml_collections.ConfigDict()
    # Local directory or Hugging Face model id.
    pretrained.model = "stabilityai/stable-diffusion-3.5-medium"

    ###### Sampling ######
    config.sample = sample = ml_collections.ConfigDict()
    # Number of sampler steps for collecting training trajectories.
    sample.num_steps = 40
    # Number of sampler steps for in-training evaluation.
    sample.eval_num_steps = 40
    # Classifier-free guidance weight (1.0 is no guidance).
    sample.guidance_scale = 4.5
    sample.eval_guidance_scale = 4.5
    # Batch size per GPU for sampling.
    sample.train_batch_size = 1
    # Group size: number of images per prompt.
    sample.num_image_per_prompt = 1
    sample.test_batch_size = 1
    # Number of sampled batches per epoch.
    sample.num_batches_per_epoch = 2
    # Use the std of all samples (True) or of the prompt group (False) for advantages.
    sample.global_std = True
    # SDE noise level a of the Flow-GRPO schedule sigma_t = a * sqrt(t / (1 - t)).
    sample.noise_level = 0.7
    # Use the same initial noise for every image of a prompt group.
    sample.same_latent = False
    # FLUX only: number and range of sampler steps that are stochastic and trained.
    sample.sde_window_size = 2
    sample.sde_window_range = (0, 10)

    ###### Training ######
    config.train = train = ml_collections.ConfigDict()
    # Batch size per GPU for training.
    train.batch_size = 1
    train.use_8bit_adam = False
    train.learning_rate = 3e-4
    train.adam_beta1 = 0.9
    train.adam_beta2 = 0.999
    train.adam_weight_decay = 1e-4
    train.adam_epsilon = 1e-8
    train.gradient_accumulation_steps = 1
    # Gradient-norm clipping.
    train.max_grad_norm = 1.0
    # Number of optimization passes ("reuse") over each sampled batch.
    train.num_inner_epochs = 1
    # Use classifier-free guidance in the training forward pass.
    train.cfg = True
    # Clip advantages to [-adv_clip_max, adv_clip_max].
    train.adv_clip_max = 5
    # PPO clip radius epsilon.
    train.clip_range = 1e-4
    # Fraction of sampler steps to train on.
    train.timestep_fraction = 1.0
    # KL regularization weight to the reference model (0 disables it).
    train.beta = 0.0
    # Optional LoRA checkpoint to start from.
    train.lora_path = None
    # Keep an EMA of the trainable weights and save it in checkpoints.
    train.ema = False

    ###### Prompts ######
    # "general_ocr": one prompt per line in <dataset>/{train,test}.txt.
    # "geneval": GenEval metadata in <dataset>/{train,test}_metadata.jsonl.
    config.prompt_fn = "general_ocr"

    ###### Reward Function ######
    # Mapping from reward name to weight, see flow_grpo/rewards.py.
    config.reward_fn = ml_collections.ConfigDict()
    config.save_dir = ""

    ###### Per-Prompt Stat Tracking ######
    config.per_prompt_stat_tracking = True

    ###### Path-variance diagnostics (law audit) ######
    config.phase0 = phase0 = ml_collections.ConfigDict()
    # Log per-timestep log-ratio statistics, the lambda estimators and ESS.
    phase0.enabled = False
    phase0.log_prefix = "phase0"
    # Clamp used only when logging ratio moments.
    phase0.ratio_clamp = 20.0

    ###### lambda-Controlled GRPO ######
    config.lambda_control = lambda_control = ml_collections.ConfigDict()
    # Master switch for every intervention below.
    lambda_control.enabled = False
    lambda_control.eps = 1e-12
    lambda_control.log_prefix = "lambda_control"
    # Log-probabilities are averaged over latent coordinates ("mean") as in
    # Flow-GRPO; this selects the reduction-matched lambda estimators.
    lambda_control.logprob_reduction = "mean"
    # First late sampler step: K_late = {late_start_step, ..., num_steps - 1}.
    lambda_control.late_start_step = 0
    # Path-variance budget tau = -log(q) / |K_late| (per coordinate).
    lambda_control.budget_tau = 0.05

    # Diagnostic z-space clipping used in the law audit.
    lambda_control.z_clip_enabled = False
    lambda_control.z_clip = 2.0

    # Analytic ratio construction replacing RatioNorm. Modes:
    #   center:              exp(log_ratio + lambda_center / 2)
    #   target_var:          LambdaNorm-T, calibrated ratio with variance nu
    #   target_var_adaptive: as target_var, with nu shrunk by
    #                        min(1, budget_tau / lambda_center) per sample
    lambda_control.norm_enabled = False
    lambda_control.norm_mode = "center"
    # Target variance nu of the calibrated log-ratio (nu = epsilon ** 2).
    lambda_control.target_logratio_var = 0.04

    # Damp-only lambda-gradient weighting w_k = min(1, sqrt(tau / lambda_k)).
    lambda_control.use_lambda_gradient_weight = False

    # Optional score-scale weight clip(s_k / step_std_ref, min, max) (ablation).
    lambda_control.use_score_scale_weight = False
    lambda_control.step_std_ref = 0.0
    lambda_control.score_weight_min = 0.5
    lambda_control.score_weight_max = 2.0

    # Primal-dual budget on the late-step path variance (baseline). The
    # multiplier beta is updated outside autograd.
    lambda_control.dual_enabled = False
    lambda_control.dual_lr = 0.01
    lambda_control.dual_beta_init = 0.0
    lambda_control.dual_beta_max = 10.0
    lambda_control.dual_warmup_steps = 0
    # Smoothed variant: squared-softplus hinge penalty and EMA-smoothed update.
    lambda_control.dual_smooth_barrier = False
    lambda_control.dual_barrier_alpha = 50.0
    lambda_control.dual_ema_gamma = 0.05
    lambda_control.dual_slack = 0.0

    # Budget enforcement: stop reusing a sampled batch once the mean late-step
    # path variance of an update exceeds budget_tau.
    lambda_control.reuse_stop_enabled = False

    ###### Local Metrics Export ######
    config.metrics = metrics = ml_collections.ConfigDict()
    metrics.local_jsonl = True
    metrics.filename = "metrics.jsonl"

    return config
