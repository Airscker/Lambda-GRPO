from collections import defaultdict
import contextlib
import os
import datetime
from concurrent import futures
import time
import json
import hashlib
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate.logging import get_logger
from diffusers import StableDiffusion3Pipeline
from diffusers.utils.torch_utils import is_compiled_module
import numpy as np
import flow_grpo.rewards
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.diffusers_patch.sd3_sde_with_logprob import sde_step_with_logprob
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
import torch
import wandb
from functools import partial
import tqdm
import tempfile
from PIL import Image
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, PeftModel
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.phase0_diagnostics import (
    add_prefixed_metrics,
    effective_sample_size_from_log_weights,
    lambda_components_from_mean_delta,
    per_timestep_ratio_diagnostics,
)

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = get_logger(__name__)

class TextPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}.txt')
        with open(self.file_path, 'r') as f:
            self.prompts = [line.strip() for line in f.readlines()]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}_metadata.jsonl')
        with open(self.file_path, 'r', encoding='utf-8') as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item['prompt'] for item in self.metadatas]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size  # Batch size per replica
        self.k = k                    # Number of repetitions per sample
        self.num_replicas = num_replicas  # Total number of replicas
        self.rank = rank              # Current replica rank
        self.seed = seed              # Random seed for synchronization
        
        # Compute the number of unique samples needed per iteration
        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, f"k can not divide n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k  # Number of unique samples
        self.epoch = 0

    def __iter__(self):
        while True:
            # Generate a deterministic random sequence to ensure all replicas are synchronized
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            
            # Randomly select m unique samples
            indices = torch.randperm(len(self.dataset), generator=g)[:self.m].tolist()
            
            # Repeat each sample k times to generate n*b total samples
            repeated_indices = [idx for idx in indices for _ in range(self.k)]
            
            # Shuffle to ensure uniform distribution
            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]
            
            # Split samples to each replica
            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])
            
            # Return current replica's sample indices
            yield per_card_samples[self.rank]
    
    def set_epoch(self, epoch):
        self.epoch = epoch  # Used to synchronize random state across epochs


def compute_text_embeddings(prompt, text_encoders, tokenizers, max_sequence_length, device):
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds = encode_prompt(
            text_encoders, tokenizers, prompt, max_sequence_length
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
    return prompt_embeds, pooled_prompt_embeds

def calculate_zero_std_ratio(prompts, gathered_rewards):
    """
    Calculate the proportion of unique prompts whose reward standard deviation is zero.
    
    Args:
        prompts: List of prompts.
        gathered_rewards: Dictionary containing rewards, must include the key 'ori_avg'.
        
    Returns:
        zero_std_ratio: Proportion of prompts with zero standard deviation.
        prompt_std_devs: Mean standard deviation across all unique prompts.
    """
    # Convert prompt list to NumPy array
    prompt_array = np.array(prompts)
    
    # Get unique prompts and their group information
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array, 
        return_inverse=True,
        return_counts=True
    )
    
    # Group rewards for each prompt
    grouped_rewards = gathered_rewards['ori_avg'][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    
    # Calculate standard deviation for each group
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    
    # Calculate the ratio of zero standard deviation
    zero_std_count = np.count_nonzero(prompt_std_devs == 0)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)
    
    return zero_std_ratio, prompt_std_devs.mean()


def zero_advantage_group_stats(prompts, gathered_rewards):
    """Per-epoch statistics of prompt groups whose rewards are all identical.

    A zero-variance group yields zero advantages and no gradient.  The mean
    reward of such groups separates saturation (all samples succeed) from
    collapse (all samples fail).  Pure NumPy on already-gathered values, so it
    draws no random numbers and cannot change the training trajectory.
    """
    rewards = np.asarray(gathered_rewards["ori_avg"], dtype=np.float64)
    groups = {}
    for prompt, reward in zip(prompts, rewards):
        groups.setdefault(prompt, []).append(reward)
    if not groups:
        return {}
    stds = np.array([np.std(values) for values in groups.values()])
    means = np.array([np.mean(values) for values in groups.values()])
    zero = stds == 0
    stats = {
        "group_count": int(len(groups)),
        "zero_std_group_count": int(zero.sum()),
        "zero_std_ratio": float(zero.mean()),
        "reward_group_std_mean": float(stds.mean()),
    }
    if zero.any():
        stats["zero_std_group_reward_mean"] = float(means[zero].mean())
        stats["zero_std_group_frac_at_max"] = float(np.mean(means[zero] >= 0.999))
        stats["zero_std_group_frac_at_min"] = float(np.mean(means[zero] <= 0.001))
    return stats


def create_generator(prompts, base_seed):
    generators = []
    for prompt in prompts:
        # Use a stable hash (SHA256), then convert it to an integer seed
        hash_digest = hashlib.sha256(prompt.encode()).digest()
        prompt_hash_int = int.from_bytes(hash_digest[:4], 'big')  # Take the first 4 bytes as part of the seed
        seed = (base_seed + prompt_hash_int) % (2**31) # Ensure the number is within a valid range
        gen = torch.Generator().manual_seed(seed)
        generators.append(gen)
    return generators

        
def compute_log_prob(transformer, pipeline, sample, j, embeds, pooled_embeds, config, return_sqrt_dt=False):
    if config.train.cfg:
        noise_pred = transformer(
            hidden_states=torch.cat([sample["latents"][:, j]] * 2),
            timestep=torch.cat([sample["timesteps"][:, j]] * 2),
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = (
            noise_pred_uncond
            + config.sample.guidance_scale
            * (noise_pred_text - noise_pred_uncond)
        )
    else:
        noise_pred = transformer(
            hidden_states=sample["latents"][:, j],
            timestep=sample["timesteps"][:, j],
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
    
    # compute the log prob of next_latents given latents under the current model
    should_return_sqrt_dt = config.rationorm or return_sqrt_dt
    step_outputs = sde_step_with_logprob(
        pipeline.scheduler,
        noise_pred.float(),
        sample["timesteps"][:, j],
        sample["latents"][:, j].float(),
        prev_sample=sample["next_latents"][:, j].float(),
        noise_level=config.sample.noise_level,
        return_sqrt_dt=should_return_sqrt_dt,
    )
    if should_return_sqrt_dt:
        prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt = step_outputs
        return prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt
    prev_sample, log_prob, prev_sample_mean, std_dev_t = step_outputs
    return prev_sample, log_prob, prev_sample_mean, std_dev_t


def analytic_z_clipped_ratio(
    log_ratio,
    prev_sample_mean,
    old_prev_sample_mean,
    std_dev_t,
    sqrt_dt,
    z_clip,
    eps,
    logprob_reduction,
):
    mean_delta = prev_sample_mean.float() - old_prev_sample_mean.float()
    transition_std = (std_dev_t.float() * sqrt_dt.float()).clamp_min(eps)
    lambda_center, lambda_var = lambda_components_from_mean_delta(
        mean_delta,
        transition_std,
        logprob_reduction=logprob_reduction,
        eps=eps,
    )
    lambda_center = lambda_center.detach()
    lambda_var = lambda_var.detach()
    z_denom = torch.sqrt(lambda_var.clamp_min(0.0) + eps)
    z = (log_ratio + 0.5 * lambda_center) / z_denom
    z_clipped = z.clamp(-z_clip, z_clip)
    clipped_log_ratio = -0.5 * lambda_center + z_clipped * z_denom
    ratio = torch.exp(clipped_log_ratio)

    with torch.no_grad():
        metrics = {
            "lambda_center": lambda_center.float().mean(),
            "lambda_var": lambda_var.float().mean(),
            "z_mean": z.detach().float().mean(),
            "z_std": z.detach().float().std(unbiased=False),
            "z_var": z.detach().float().var(unbiased=False),
            "z_clipfrac": (z.detach().abs() > z_clip).float().mean(),
            "clipped_log_ratio_mean": clipped_log_ratio.detach().float().mean(),
            "clipped_ratio_mean": ratio.detach().float().mean(),
        }

    return ratio, metrics


def analytic_lambda_normalized_ratio(
    log_ratio,
    prev_sample_mean,
    old_prev_sample_mean,
    std_dev_t,
    sqrt_dt,
    eps,
    logprob_reduction,
    mode="center",
    target_logratio_var=0.04,
    lambda_budget_target=0.05,
):
    mean_delta = prev_sample_mean.float() - old_prev_sample_mean.float()
    transition_std = (std_dev_t.float() * sqrt_dt.float()).clamp_min(eps)
    lambda_center, lambda_var = lambda_components_from_mean_delta(
        mean_delta,
        transition_std,
        logprob_reduction=logprob_reduction,
        eps=eps,
    )
    lambda_center = lambda_center.detach()
    lambda_var = lambda_var.detach()

    if mode == "center":
        ratio_logit = log_ratio + 0.5 * lambda_center
        norm_temperature = log_ratio.new_tensor(1.0)
    elif mode in ("target_var", "target_var_adaptive"):
        target_var = log_ratio.new_tensor(float(target_logratio_var)).clamp_min(eps)
        if mode == "target_var_adaptive":
            budget = log_ratio.new_tensor(float(lambda_budget_target)).clamp_min(eps)
            shrink = (budget / (lambda_center.clamp_min(0.0) + eps)).clamp(max=1.0)
            target_var = target_var * shrink
        target_std = torch.sqrt(target_var)
        z = (log_ratio + 0.5 * lambda_center) / torch.sqrt(lambda_var.clamp_min(0.0) + eps)
        normalized_logit = target_std * z - 0.5 * target_var
        # On the first reuse pass old and current policies are identical, so
        # lambda_var is exactly zero and a target-variance reconstruction is
        # undefined.  Avoid amplifying its gradient by 1/sqrt(eps); switch to
        # the centered ratio until a measurable path variance exists.
        variance_floor = log_ratio.new_tensor(
            max(float(eps), float(target_logratio_var) * 1e-6)
        )
        ratio_logit = torch.where(
            lambda_var > variance_floor,
            normalized_logit,
            log_ratio + 0.5 * lambda_center,
        )
        norm_temperature = target_std
    else:
        raise ValueError(f"Unknown analytic lambda-Norm mode: {mode}")

    ratio = torch.exp(ratio_logit)

    with torch.no_grad():
        if mode in ("target_var", "target_var_adaptive"):
            z_mean = z.detach().float().mean()
            z_std = z.detach().float().std(unbiased=False)
        else:
            z_mean = log_ratio.new_tensor(0.0)
            z_std = log_ratio.new_tensor(0.0)
        metrics = {
            "norm_lambda_center": lambda_center.float().mean(),
            "norm_lambda_var": lambda_var.float().mean(),
            "norm_temperature": norm_temperature.detach().float(),
            # The centering-only modes reconstruct no target variance; log
            # zero there instead of reading an undefined target_var.
            "norm_target_logratio_var": (
                target_var.detach().float().mean()
                if mode in ("target_var", "target_var_adaptive")
                else log_ratio.new_tensor(0.0)
            ),
            "norm_base_target_logratio_var": log_ratio.new_tensor(float(target_logratio_var)).float(),
            "norm_z_mean": z_mean,
            "norm_z_std": z_std,
            "norm_log_ratio_mean": ratio_logit.detach().float().mean(),
            "norm_log_ratio_std": ratio_logit.detach().float().std(unbiased=False),
            "norm_ratio_mean": ratio.detach().float().mean(),
        }

    return ratio, metrics


def lambda_norm_score_weight(std_dev_t, sqrt_dt, lambda_control_config):
    step_std = (std_dev_t.float() * sqrt_dt.float()).detach()
    step_std_mean = step_std.mean()
    step_std_ref = float(getattr(lambda_control_config, "step_std_ref", 0.0))
    if step_std_ref <= 0.0:
        return step_std_mean.new_tensor(1.0), step_std_mean
    weight = step_std_mean / step_std_mean.new_tensor(step_std_ref)
    weight = weight.clamp(
        min=float(lambda_control_config.score_weight_min),
        max=float(lambda_control_config.score_weight_max),
    )
    return weight, step_std_mean


def lambda_gradient_weight(lambda_center, lambda_control_config):
    """Damp-only weight w_k = min(1, sqrt(tau / lambda_k)) for the per-step loss."""
    tau = lambda_center.new_tensor(
        float(lambda_control_config.budget_tau)
    ).clamp_min(lambda_control_config.eps)
    lambda_center = lambda_center.detach().clamp_min(0.0)
    weight = torch.sqrt(tau / lambda_center.clamp_min(lambda_control_config.eps)).clamp(max=1.0)
    return weight


def smooth_squared_hinge(value, alpha):
    alpha_t = value.new_tensor(float(alpha))
    return (torch.nn.functional.softplus(alpha_t * value) / alpha_t).pow(2)


def write_metrics_jsonl(path, metrics):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serializable_metrics = {}
    for key, value in metrics.items():
        if torch.is_tensor(value):
            serializable_metrics[key] = value.detach().float().cpu().item()
        elif isinstance(value, np.generic):
            serializable_metrics[key] = value.item()
        else:
            serializable_metrics[key] = value
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(serializable_metrics) + "\n")


def eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, reward_fn, executor, autocast, num_train_timesteps, ema, transformer_trainable_parameters):
    if config.train.ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.test_batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.test_batch_size, 1)

    # test_dataloader = itertools.islice(test_dataloader, 2)
    all_rewards = defaultdict(list)
    for test_batch in tqdm(
            test_dataloader,
            desc="Eval: ",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
        prompts, prompt_metadata = test_batch
        prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
            prompts, 
            text_encoders, 
            tokenizers, 
            max_sequence_length=128, 
            device=accelerator.device
        )
        # The last batch may not be full batch_size
        if len(prompt_embeds)<len(sample_neg_prompt_embeds):
            sample_neg_prompt_embeds = sample_neg_prompt_embeds[:len(prompt_embeds)]
            sample_neg_pooled_prompt_embeds = sample_neg_pooled_prompt_embeds[:len(prompt_embeds)]
        with autocast():
            with torch.no_grad():
                images, _, _ = pipeline_with_logprob(
                    pipeline,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_prompt_embeds=sample_neg_prompt_embeds,
                    negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution, 
                    noise_level=0,
                )
        rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=False)
        # yield to to make sure reward computation starts
        time.sleep(0)
        rewards, reward_metadata = rewards.result()

        for key, value in rewards.items():
            rewards_gather = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
            all_rewards[key].append(rewards_gather)
    
    last_batch_images_gather = accelerator.gather(torch.as_tensor(images, device=accelerator.device)).cpu().numpy()
    last_batch_prompt_ids = tokenizers[0](
        prompts,
        padding="max_length",
        max_length=256,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(accelerator.device)
    last_batch_prompt_ids_gather = accelerator.gather(last_batch_prompt_ids).cpu().numpy()
    last_batch_prompts_gather = pipeline.tokenizer.batch_decode(
        last_batch_prompt_ids_gather, skip_special_tokens=True
    )
    last_batch_rewards_gather = {}
    for key, value in rewards.items():
        last_batch_rewards_gather[key] = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()

    all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}
    if accelerator.is_main_process:
        with tempfile.TemporaryDirectory() as tmpdir:
            num_samples = min(15, len(last_batch_images_gather))
            # sample_indices = random.sample(range(len(images)), num_samples)
            sample_indices = range(num_samples)
            for idx, index in enumerate(sample_indices):
                image = last_batch_images_gather[index]
                pil = Image.fromarray(
                    (image.transpose(1, 2, 0) * 255).astype(np.uint8)
                )
                pil = pil.resize((config.resolution, config.resolution))
                pil.save(os.path.join(tmpdir, f"{idx}.jpg"))
            sampled_prompts = [last_batch_prompts_gather[index] for index in sample_indices]
            sampled_rewards = [{k: last_batch_rewards_gather[k][index] for k in last_batch_rewards_gather} for index in sample_indices]
            for key, value in all_rewards.items():
                print(key, value.shape)
            wandb.log(
                {
                    "eval_images": [
                        wandb.Image(
                            os.path.join(tmpdir, f"{idx}.jpg"),
                            caption=f"{prompt:.1000} | " + " | ".join(f"{k}: {v:.2f}" for k, v in reward.items() if v != -10),
                        )
                        for idx, (prompt, reward) in enumerate(zip(sampled_prompts, sampled_rewards))
                    ],
                    **{f"eval_reward_{key}": np.mean(value[value != -10]) for key, value in all_rewards.items()},
                },
                step=global_step,
            )
    if config.train.ema:
        ema.copy_temp_to(transformer_trainable_parameters)

def unwrap_model(model, accelerator):
    model = accelerator.unwrap_model(model)
    model = model._orig_mod if is_compiled_module(model) else model
    return model

def save_ckpt(save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config):
    save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        if config.train.ema:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
        unwrap_model(transformer, accelerator).save_pretrained(save_root_lora)
        if config.train.ema:
            ema.copy_temp_to(transformer_trainable_parameters)

def main(_):
    # basic Accelerate and logging setup
    config = FLAGS.config
    if bool(getattr(config, "deterministic_algorithms", False)):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if bool(getattr(config, "force_math_sdp", False)):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    phase0_config = getattr(config, "phase0", None)
    phase0_enabled = bool(phase0_config and phase0_config.enabled)
    lambda_control_config = getattr(config, "lambda_control", None)
    lambda_control_enabled = bool(lambda_control_config and lambda_control_config.enabled)
    lambda_z_clip_enabled = bool(
        lambda_control_enabled and lambda_control_config.z_clip_enabled
    )
    lambda_norm_enabled = bool(
        lambda_control_enabled
        and getattr(lambda_control_config, "norm_enabled", False)
    )
    lambda_dual_enabled = bool(
        lambda_control_enabled and lambda_control_config.dual_enabled
    )
    lambda_dual_smooth_barrier = bool(
        lambda_dual_enabled
        and getattr(lambda_control_config, "dual_smooth_barrier", False)
    )
    lambda_reuse_stop_enabled = bool(
        lambda_control_enabled
        and getattr(lambda_control_config, "reuse_stop_enabled", False)
    )
    needs_transition_diagnostics = phase0_enabled or lambda_control_enabled

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    # number of timesteps within each trajectory to train on
    num_train_timesteps = int(config.sample.num_steps * config.train.timestep_fraction)

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        # log_with="wandb",
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        # we always accumulate gradients across timesteps; we want config.train.gradient_accumulation_steps to be the
        # number of *samples* we accumulate across, so we need to multiply by the number of training timesteps to get
        # the total number of optimizer steps to accumulate across.
        gradient_accumulation_steps=config.train.gradient_accumulation_steps * num_train_timesteps,
    )
    beta_lambda = torch.tensor(
        float(lambda_control_config.dual_beta_init if lambda_dual_enabled else 0.0),
        device=accelerator.device,
    )
    lambda_late_ema = None
    if accelerator.is_main_process:
        # Metrics are always written to metrics.jsonl; W&B logging is optional.
        wandb.init(
            project=config.run_project,
            name=config.run_name,
            config=config.to_dict(),
            mode=None if bool(getattr(config, "use_wandb", False)) else "disabled",
        )
    logger.info(f"\n{config}")

    # set seed (device_specific is very important to get different prompts on different devices)
    set_seed(config.seed, device_specific=True)

    # Materialize the large frozen components directly in the training dtype.
    # Loading them as fp32 first causes an avoidable CPU/GPU peak on 48 GB GPUs.
    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    # load scheduler, tokenizer and models.
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        config.pretrained.model,
        torch_dtype=inference_dtype,
        low_cpu_mem_usage=True,
    )
    # freeze parameters of models to save more memory
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.text_encoder_3.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3]

    # disable safety checker
    pipeline.safety_checker = None
    # make the progress bar nicer
    pipeline.set_progress_bar_config(
        position=1,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    # Move vae and text_encoder to device and cast to inference_dtype
    pipeline.vae.to(accelerator.device, dtype=torch.float32)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_3.to(accelerator.device, dtype=inference_dtype)
    
    pipeline.transformer.to(accelerator.device)

    if config.use_lora:
        # Set correct lora layers
        target_modules = [
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "attn.to_k",
            "attn.to_out.0",
            "attn.to_q",
            "attn.to_v",
        ]
        transformer_lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            pipeline.transformer = PeftModel.from_pretrained(pipeline.transformer, config.train.lora_path)
            # After loading with PeftModel.from_pretrained, all parameters have requires_grad set to False. You need to call set_adapter to enable gradients for the adapter parameters.
            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)
    
    transformer = pipeline.transformer
    if config.use_lora:
        # AMP's GradScaler requires trainable weights to remain fp32.  Keep the
        # frozen backbone in the inference dtype while promoting only adapters.
        for parameter in transformer.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(torch.float32)
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    # This ema setting affects the previous 20 × 8 = 160 steps on average.
    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=8, device=accelerator.device)
    
    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # Initialize the optimizer
    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    # prepare prompt and reward fn
    reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
    eval_reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)

    if config.prompt_fn == "general_ocr":
        train_dataset = TextPromptDataset(config.dataset, 'train')
        test_dataset = TextPromptDataset(config.dataset, 'test')

        # Create an infinite-loop DataLoader
        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42
        )

        # Create a DataLoader; note that shuffling is not needed here because it’s controlled by the Sampler.
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=1,
            collate_fn=TextPromptDataset.collate_fn,
            # persistent_workers=True
        )

        # Create a regular DataLoader
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=TextPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    
    elif config.prompt_fn == "geneval":
        train_dataset = GenevalPromptDataset(config.dataset, 'train')
        test_dataset = GenevalPromptDataset(config.dataset, 'test')

        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42
        )

        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=1,
            collate_fn=GenevalPromptDataset.collate_fn,
            # persistent_workers=True
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=GenevalPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    else:
        raise NotImplementedError("Only general_ocr is supported with dataset")


    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.train_batch_size, 1, 1)
    train_neg_prompt_embeds = neg_prompt_embed.repeat(config.train.batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.train_batch_size, 1)
    train_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.train.batch_size, 1)

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    # initialize stat tracker
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    # for some reason, autocast is necessary for non-lora training but for lora training it isn't necessary and it uses
    # more memory
    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast
    # autocast = accelerator.autocast

    # Prepare everything with our `accelerator`.
    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(transformer, optimizer, train_dataloader, test_dataloader)

    # executor to perform callbacks asynchronously. this is beneficial for the llava callbacks which makes a request to a
    # remote server running llava inference.
    executor = futures.ThreadPoolExecutor(max_workers=8)
    metrics_config = getattr(config, "metrics", None)
    metrics_jsonl_path = None
    if metrics_config and metrics_config.local_jsonl:
        metrics_jsonl_path = os.path.join(config.save_dir, config.run_name, metrics_config.filename)

    # Train!
    samples_per_epoch = (
        config.sample.train_batch_size
        * accelerator.num_processes
        * config.sample.num_batches_per_epoch
    )
    total_train_batch_size = (
        config.train.batch_size
        * accelerator.num_processes
        * config.train.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(
        f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}"
    )
    logger.info("")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}"
    )
    logger.info(
        f"  Number of gradient updates per inner epoch = {samples_per_epoch // total_train_batch_size}"
    )
    logger.info(f"  Number of inner epochs = {config.train.num_inner_epochs}")
    # assert config.sample.train_batch_size >= config.train.batch_size
    # assert config.sample.train_batch_size % config.train.batch_size == 0
    # assert samples_per_epoch % total_train_batch_size == 0

    epoch = 0
    global_step = 0
    train_iter = iter(train_dataloader)
    latest_reward_info = {}
    max_train_steps = int(getattr(config, "max_train_steps", 0) or 0)
    save_steps = int(getattr(config, "save_steps", 0) or 0)
    zero_adv_stall_epochs = int(getattr(config, "zero_advantage_stall_epochs", 0) or 0)
    consecutive_zero_adv_epochs = 0
    epochs_jsonl_path = (
        os.path.join(os.path.dirname(metrics_jsonl_path), "epochs.jsonl")
        if metrics_jsonl_path
        else None
    )

    while epoch < config.num_epochs and (
        max_train_steps <= 0 or global_step < max_train_steps
    ):
        #################### EVAL ####################
        pipeline.transformer.eval()
        if config.eval_freq > 0 and epoch % config.eval_freq == 0 and epoch > 0:
            eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, eval_reward_fn, executor, autocast, num_train_timesteps, ema, transformer_trainable_parameters)
        if save_steps <= 0 and config.save_freq > 0 and epoch % config.save_freq == 0 and epoch > 0 and accelerator.is_main_process:
            save_ckpt(config.save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config)

        #################### SAMPLING ####################
        pipeline.transformer.eval()
        samples = []
        prompts = []
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            prompts, prompt_metadata = next(train_iter)

            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts, 
                text_encoders, 
                tokenizers, 
                max_sequence_length=128, 
                device=accelerator.device
            )
            prompt_ids = tokenizers[0](
                prompts,
                padding="max_length",
                max_length=256,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(accelerator.device)

            # sample
            if config.sample.same_latent:
                generator = create_generator(prompts, base_seed=epoch*10000+i)
            else:
                generator = None
            with autocast():
                with torch.no_grad():
                    pipeline_outputs = pipeline_with_logprob(
                        pipeline,
                        prompt_embeds=prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        negative_prompt_embeds=sample_neg_prompt_embeds,
                        negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        output_type="pt",
                        height=config.resolution,
                        width=config.resolution,
                        noise_level=config.sample.noise_level,
                        generator=generator,
                        return_prev_sample_mean=config.rationorm or needs_transition_diagnostics,
                    )
                    if config.rationorm or needs_transition_diagnostics:
                        images, latents, log_probs, prev_sample_mean = pipeline_outputs
                    else:
                        images, latents, log_probs = pipeline_outputs

            latents = torch.stack(
                latents, dim=1
            )  # (batch_size, num_steps + 1, 16, 96, 96)
            log_probs = torch.stack(log_probs, dim=1)  # shape after stack (batch_size, num_steps)
            if config.rationorm or needs_transition_diagnostics:
                prev_sample_mean = torch.stack(prev_sample_mean, dim=1)
            else:
                prev_sample_mean = log_probs

            timesteps = pipeline.scheduler.timesteps.repeat(
                config.sample.train_batch_size, 1
            )  # (batch_size, num_steps)

            # compute rewards asynchronously
            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=True)
            # yield to to make sure reward computation starts
            time.sleep(0)

            samples.append(
                {
                    "prompt_ids": prompt_ids,
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "timesteps": timesteps,
                    "latents": latents[
                        :, :-1
                    ],  # each entry is the latent before timestep t
                    "next_latents": latents[
                        :, 1:
                    ],  # each entry is the latent after timestep t
                    "prev_sample_mean": prev_sample_mean,
                    "log_probs": log_probs,
                    "rewards": rewards,
                }
            )

        # wait for all rewards to be computed
        for sample in tqdm(
            samples,
            desc="Waiting for rewards",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            rewards, reward_metadata = sample["rewards"].result()
            # accelerator.print(reward_metadata)
            sample["rewards"] = {
                key: torch.as_tensor(value, device=accelerator.device).float()
                for key, value in rewards.items()
            }

        # collate samples into dict where each entry has shape (num_batches_per_epoch * sample.batch_size, ...)
        samples = {
            k: torch.cat([s[k] for s in samples], dim=0)
            if not isinstance(samples[0][k], dict)
            else {
                sub_key: torch.cat([s[k][sub_key] for s in samples], dim=0)
                for sub_key in samples[0][k]
            }
            for k in samples[0].keys()
        }

        if epoch % 10 == 0 and accelerator.is_main_process:
            # this is a hack to force wandb to log the images as JPEGs instead of PNGs
            with tempfile.TemporaryDirectory() as tmpdir:
                num_samples = min(15, len(images))
                sample_indices = random.sample(range(len(images)), num_samples)

                for idx, i in enumerate(sample_indices):
                    image = images[i]
                    pil = Image.fromarray(
                        (image.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    )
                    pil = pil.resize((config.resolution, config.resolution))
                    pil.save(os.path.join(tmpdir, f"{idx}.jpg"))  # 使用新的索引

                sampled_prompts = [prompts[i] for i in sample_indices]
                sampled_rewards = [rewards['avg'][i] for i in sample_indices]

                wandb.log(
                    {
                        "images": [
                            wandb.Image(
                                os.path.join(tmpdir, f"{idx}.jpg"),
                                caption=f"{prompt:.100} | avg: {avg_reward:.2f}",
                            )
                            for idx, (prompt, avg_reward) in enumerate(zip(sampled_prompts, sampled_rewards))
                        ],
                    },
                    step=global_step,
                )
        samples["rewards"]["ori_avg"] = samples["rewards"]["avg"]
        # The purpose of repeating `adv` along the timestep dimension here is to make it easier to introduce timestep-dependent advantages later, such as adding a KL reward.
        samples["rewards"]["avg"] = samples["rewards"]["avg"].unsqueeze(1).repeat(1, num_train_timesteps)
        # gather rewards across processes
        gathered_rewards = {key: accelerator.gather(value) for key, value in samples["rewards"].items()}
        gathered_rewards = {key: value.cpu().numpy() for key, value in gathered_rewards.items()}
        latest_reward_info = {
            f"reward_{key}": value.mean()
            for key, value in gathered_rewards.items()
            if "_strict_accuracy" not in key and "_accuracy" not in key
        }
        # log rewards and images
        if accelerator.is_main_process:
            wandb.log(
                {
                    "epoch": epoch,
                    **latest_reward_info,
                },
                step=global_step,
            )

        epoch_group_stats = {}
        # per-prompt mean/std tracking
        if config.per_prompt_stat_tracking:
            # gather the prompts across processes
            prompt_ids = accelerator.gather(samples["prompt_ids"]).cpu().numpy()
            prompts = pipeline.tokenizer.batch_decode(
                prompt_ids, skip_special_tokens=True
            )
            advantages = stat_tracker.update(prompts, gathered_rewards['avg'])
            if accelerator.is_local_main_process:
                print("len(prompts)", len(prompts))
                print("len unique prompts", len(set(prompts)))

            group_size, trained_prompt_num = stat_tracker.get_stats()

            zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(prompts, gathered_rewards)
            epoch_group_stats = zero_advantage_group_stats(prompts, gathered_rewards)

            if accelerator.is_main_process:
                wandb.log(
                    {
                        "group_size": group_size,
                        "trained_prompt_num": trained_prompt_num,
                        "zero_std_ratio": zero_std_ratio,
                        "reward_std_mean": reward_std_mean,
                    },
                    step=global_step,
                )
            stat_tracker.clear()
        else:
            advantages = (gathered_rewards['avg'] - gathered_rewards['avg'].mean()) / (gathered_rewards['avg'].std() + 1e-4)

        # ungather advantages; we only need to keep the entries corresponding to the samples on this process
        advantages = torch.as_tensor(advantages)
        samples["advantages"] = (
            advantages.reshape(accelerator.num_processes, -1, advantages.shape[-1])[accelerator.process_index]
            .to(accelerator.device)
        )
        if accelerator.is_local_main_process:
            print("advantages: ", samples["advantages"].abs().mean())

        del samples["rewards"]
        del samples["prompt_ids"]

        # Get the mask for samples where all advantages are zero across the time dimension
        mask = (samples["advantages"].abs().sum(dim=1) != 0)
        
        # If the number of True values in mask is not divisible by config.sample.num_batches_per_epoch,
        # randomly change some False values to True to make it divisible
        num_batches = config.sample.num_batches_per_epoch
        true_count = mask.sum()
        if true_count % num_batches != 0:
            false_indices = torch.where(~mask)[0]
            num_to_change = num_batches - (true_count % num_batches)
            if len(false_indices) >= num_to_change:
                random_indices = torch.randperm(len(false_indices))[:num_to_change]
                mask[false_indices[random_indices]] = True
        if accelerator.is_main_process:
            wandb.log(
                {
                    "actual_batch_size": mask.sum().item()//config.sample.num_batches_per_epoch,
                },
                step=global_step,
            )
        # Filter out samples where the entire time dimension of advantages is zero
        samples = {k: v[mask] for k, v in samples.items()}

        total_batch_size, num_timesteps = samples["timesteps"].shape
        skipped_epoch = total_batch_size == 0
        if accelerator.is_main_process and epochs_jsonl_path:
            write_metrics_jsonl(
                epochs_jsonl_path,
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "skipped": bool(skipped_epoch),
                    "kept_samples": int(total_batch_size),
                    **latest_reward_info,
                    **epoch_group_stats,
                },
            )
        if skipped_epoch:
            consecutive_zero_adv_epochs += 1
            if accelerator.is_local_main_process:
                print("Skipping epoch because all sampled advantages are zero.")
            if (
                zero_adv_stall_epochs > 0
                and consecutive_zero_adv_epochs >= zero_adv_stall_epochs
            ):
                if accelerator.is_main_process:
                    stall_record = {
                        "rule": "consecutive zero-advantage epochs",
                        "threshold": zero_adv_stall_epochs,
                        "consecutive_zero_advantage_epochs": consecutive_zero_adv_epochs,
                        "epoch": epoch,
                        "global_step": global_step,
                        "max_train_steps": max_train_steps,
                        "recorded_at": datetime.datetime.now().isoformat(),
                    }
                    os.makedirs(config.save_dir, exist_ok=True)
                    with open(os.path.join(config.save_dir, "stall.json"), "w", encoding="utf-8") as f:
                        json.dump(stall_record, f, indent=2)
                    print(
                        f"Stopping: {consecutive_zero_adv_epochs} consecutive "
                        f"zero-advantage epochs at global step {global_step}."
                    )
                break
            epoch += 1
            continue
        consecutive_zero_adv_epochs = 0
        # assert (
        #     total_batch_size
        #     == config.sample.train_batch_size * config.sample.num_batches_per_epoch
        # )
        assert num_timesteps == config.sample.num_steps

        #################### TRAINING ####################
        lambda_stop_reuse = False
        for inner_epoch in range(config.train.num_inner_epochs):
            if lambda_stop_reuse:
                if accelerator.is_local_main_process:
                    print(
                        "Stopping inner epochs early because late-path lambda "
                        "exceeded the reuse budget."
                    )
                break
            if max_train_steps > 0 and global_step >= max_train_steps:
                break
            # shuffle samples along batch dimension
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}

            # rebatch for training
            samples_batched = {
                k: v.reshape(-1, total_batch_size//config.sample.num_batches_per_epoch, *v.shape[1:])
                for k, v in samples.items()
            }

            # dict of lists -> list of dicts for easier iteration
            samples_batched = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            # train
            pipeline.transformer.train()
            info = defaultdict(list)
            for i, sample in tqdm(
                list(enumerate(samples_batched)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not accelerator.is_local_main_process,
            ):
                if max_train_steps > 0 and global_step >= max_train_steps:
                    break
                if config.train.cfg:
                    # concat negative prompts to sample prompts to avoid two forward passes
                    embeds = torch.cat(
                        [train_neg_prompt_embeds[:len(sample["prompt_embeds"])], sample["prompt_embeds"]]
                    )
                    pooled_embeds = torch.cat(
                        [train_neg_pooled_prompt_embeds[:len(sample["pooled_prompt_embeds"])], sample["pooled_prompt_embeds"]]
                    )
                else:
                    embeds = sample["prompt_embeds"]
                    pooled_embeds = sample["pooled_prompt_embeds"]

                train_timesteps = [step_index  for step_index in range(num_train_timesteps)]
                if phase0_enabled:
                    phase0_path_log_ratio = torch.zeros(
                        sample["log_probs"].shape[0],
                        device=sample["log_probs"].device,
                        dtype=torch.float32,
                    )
                for j in tqdm(
                    train_timesteps,
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not accelerator.is_local_main_process,
                ):
                    with accelerator.accumulate(transformer):
                        with autocast():
                            if config.rationorm or needs_transition_diagnostics:
                                prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt = compute_log_prob(
                                    transformer,
                                    pipeline,
                                    sample,
                                    j,
                                    embeds,
                                    pooled_embeds,
                                    config,
                                    return_sqrt_dt=needs_transition_diagnostics,
                                )
                            else:
                                prev_sample, log_prob, prev_sample_mean, std_dev_t = compute_log_prob(
                                    transformer,
                                    pipeline,
                                    sample,
                                    j,
                                    embeds,
                                    pooled_embeds,
                                    config,
                                )
                            if config.train.beta > 0:
                                with torch.no_grad():
                                    with transformer.module.disable_adapter():
                                        if config.rationorm or needs_transition_diagnostics:
                                            _, _, prev_sample_mean_ref, _, _ = compute_log_prob(
                                                transformer,
                                                pipeline,
                                                sample,
                                                j,
                                                embeds,
                                                pooled_embeds,
                                                config,
                                                return_sqrt_dt=needs_transition_diagnostics,
                                            )
                                        else:
                                            _, _, prev_sample_mean_ref, _ = compute_log_prob(
                                                transformer,
                                                pipeline,
                                                sample,
                                                j,
                                                embeds,
                                                pooled_embeds,
                                                config,
                                            )

                        # grpo logic
                        advantages = torch.clamp(
                            sample["advantages"][:, j],
                            -config.train.adv_clip_max,
                            config.train.adv_clip_max,
                        )
                        log_ratio = log_prob - sample["log_probs"][:, j]
                        lambda_norm_weight = None
                        if lambda_z_clip_enabled:
                            ratio, lambda_control_metrics = analytic_z_clipped_ratio(
                                log_ratio,
                                prev_sample_mean,
                                sample["prev_sample_mean"][:, j],
                                std_dev_t,
                                sqrt_dt,
                                z_clip=lambda_control_config.z_clip,
                                eps=lambda_control_config.eps,
                                logprob_reduction=lambda_control_config.logprob_reduction,
                            )
                            add_prefixed_metrics(
                                info,
                                lambda_control_metrics,
                                f"{lambda_control_config.log_prefix}/timestep_{j:02d}",
                            )
                        elif lambda_norm_enabled:
                            ratio, lambda_control_metrics = analytic_lambda_normalized_ratio(
                                log_ratio,
                                prev_sample_mean,
                                sample["prev_sample_mean"][:, j],
                                std_dev_t,
                                sqrt_dt,
                                eps=lambda_control_config.eps,
                                logprob_reduction=lambda_control_config.logprob_reduction,
                                mode=lambda_control_config.norm_mode,
                                target_logratio_var=lambda_control_config.target_logratio_var,
                                lambda_budget_target=lambda_control_config.budget_tau,
                            )
                            if lambda_control_config.use_lambda_gradient_weight:
                                lambda_norm_weight = lambda_gradient_weight(
                                    lambda_control_metrics["norm_lambda_center"],
                                    lambda_control_config,
                                )
                                lambda_control_metrics["norm_lambda_gradient_weight"] = (
                                    lambda_norm_weight.detach().float()
                                )
                            if lambda_control_config.use_score_scale_weight:
                                score_weight, step_std_mean = lambda_norm_score_weight(
                                    std_dev_t,
                                    sqrt_dt,
                                    lambda_control_config,
                                )
                                if lambda_norm_weight is None:
                                    lambda_norm_weight = score_weight
                                else:
                                    lambda_norm_weight = lambda_norm_weight * score_weight
                                lambda_control_metrics["norm_score_weight"] = (
                                    score_weight.detach().float()
                                )
                                lambda_control_metrics["norm_step_std_mean"] = (
                                    step_std_mean.detach().float()
                                )
                            add_prefixed_metrics(
                                info,
                                lambda_control_metrics,
                                f"{lambda_control_config.log_prefix}/timestep_{j:02d}",
                            )
                        elif config.rationorm:
                            sigma_t = std_dev_t.mean()
                            ratio_mean_bias = (prev_sample_mean - sample["prev_sample_mean"][:, j]).pow(2).mean(dim=tuple(range(1, log_prob.ndim)))
                            ratio_mean_bias = ratio_mean_bias / (2 * (sqrt_dt.mean() * sigma_t) ** 2)
                            ratio = torch.exp((log_ratio + ratio_mean_bias) * (sqrt_dt.mean() * sigma_t))
                        else:
                            ratio = torch.exp(log_ratio)

                        # Primal-dual budget on the late-step path variance (baseline):
                        # loss += beta * (Lambda_late - tau), or beta * phi_alpha(Lambda_late - tau)
                        # with the smoothed hinge and an EMA multiplier update.
                        lambda_dual_penalty = None
                        lambda_dual_active = (
                            lambda_dual_enabled
                            and global_step >= lambda_control_config.dual_warmup_steps
                            and j >= lambda_control_config.late_start_step
                        )
                        if lambda_dual_active:
                            mean_delta = prev_sample_mean.float() - sample["prev_sample_mean"][:, j].float()
                            transition_std = (std_dev_t.float() * sqrt_dt.float()).clamp_min(
                                lambda_control_config.eps
                            )
                            lambda_center_i, _ = lambda_components_from_mean_delta(
                                mean_delta,
                                transition_std,
                                logprob_reduction=lambda_control_config.logprob_reduction,
                                eps=lambda_control_config.eps,
                            )
                            lambda_center_k = lambda_center_i.mean()
                            lambda_violation = lambda_center_k - lambda_control_config.budget_tau
                            if lambda_dual_smooth_barrier:
                                lambda_barrier = smooth_squared_hinge(
                                    lambda_violation,
                                    lambda_control_config.dual_barrier_alpha,
                                )
                                lambda_dual_penalty = beta_lambda.detach() * lambda_barrier
                                info["lambda_control/dual_barrier"].append(
                                    lambda_barrier.detach().float()
                                )
                            else:
                                lambda_dual_penalty = beta_lambda.detach() * lambda_violation
                            info["lambda_control/dual_lambda_center"].append(
                                lambda_center_k.detach().float()
                            )
                            info["lambda_control/dual_violation"].append(
                                lambda_violation.detach().float()
                            )
                            info["lambda_control/dual_penalty"].append(
                                lambda_dual_penalty.detach().float()
                            )
                            info["lambda_control/dual_beta"].append(
                                beta_lambda.detach().float()
                            )
                            info["lambda_control/lambda_center"].append(
                                lambda_center_k.detach().float()
                            )
                        elif lambda_dual_enabled:
                            info["lambda_control/dual_penalty"].append(log_ratio.new_tensor(0.0))
                            info["lambda_control/dual_beta"].append(beta_lambda.detach().float())

                        if phase0_enabled:
                            phase0_metrics = per_timestep_ratio_diagnostics(
                                log_ratio,
                                prev_sample_mean,
                                sample["prev_sample_mean"][:, j],
                                std_dev_t,
                                sqrt_dt,
                                ratio_clamp=phase0_config.ratio_clamp,
                                logprob_reduction=lambda_control_config.logprob_reduction,
                            )
                            phase0_prefix = f"{phase0_config.log_prefix}/timestep_{j:02d}"
                            add_prefixed_metrics(info, phase0_metrics, phase0_prefix)
                            phase0_path_log_ratio = phase0_path_log_ratio + log_ratio.detach().float()
                            info[f"{phase0_config.log_prefix}/path_ess_prefix"].append(
                                effective_sample_size_from_log_weights(phase0_path_log_ratio)
                            )
                            if j == train_timesteps[-1]:
                                info[f"{phase0_config.log_prefix}/path_ess"].append(
                                    effective_sample_size_from_log_weights(phase0_path_log_ratio)
                                )

                        unclipped_loss = -advantages * ratio
                        clipped_loss = -advantages * torch.clamp(
                            ratio,
                            1.0 - config.train.clip_range,
                            1.0 + config.train.clip_range,
                        )
                        policy_loss_i = torch.maximum(unclipped_loss, clipped_loss)
                        if lambda_norm_weight is not None:
                            policy_loss_i = lambda_norm_weight * policy_loss_i
                        policy_loss = torch.mean(policy_loss_i)

                        if config.rationorm:
                            policy_loss = policy_loss / (sqrt_dt.mean()**2)

                        if config.train.beta > 0:
                            kl_loss = ((prev_sample_mean - prev_sample_mean_ref) ** 2).mean(dim=(1,2,3), keepdim=True) / (2 * std_dev_t ** 2)
                            kl_loss = torch.mean(kl_loss)
                            loss = policy_loss + config.train.beta * kl_loss
                        else:
                            loss = policy_loss

                        if lambda_dual_penalty is not None:
                            loss = loss + lambda_dual_penalty

                        info["approx_kl"].append(
                            0.5
                            * torch.mean(log_ratio ** 2)
                        )
                        info["clipfrac"].append(
                            torch.mean(
                                (
                                    torch.abs(ratio - 1.0) > config.train.clip_range
                                ).float()
                            )
                        )
                        info["clipfrac_gt_one"].append(
                            torch.mean(
                                (
                                    ratio - 1.0 > config.train.clip_range
                                ).float()
                            )
                        )
                        info["clipfrac_lt_one"].append(
                            torch.mean(
                                (
                                    1.0 - ratio > config.train.clip_range
                                ).float()
                            )
                        )
                        info["policy_loss"].append(policy_loss)
                        if config.train.beta > 0:
                            info["kl_loss"].append(kl_loss)

                        info["loss"].append(loss)

                        # backward pass
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            grad_norm = accelerator.clip_grad_norm_(
                                transformer.parameters(), config.train.max_grad_norm
                            )
                            if grad_norm is not None:
                                info["grad_norm"].append(grad_norm.detach().float())
                        optimizer.step()
                        optimizer.zero_grad()

                    # Checks if the accelerator has performed an optimization step behind the scenes
                    if accelerator.sync_gradients:
                        # assert (j == train_timesteps[-1]) and (
                        #     i + 1
                        # ) % config.train.gradient_accumulation_steps == 0
                        # log training-related stuff
                        dual_update_info = {}
                        if lambda_dual_enabled and info.get("lambda_control/dual_lambda_center"):
                            lambda_late = torch.mean(
                                torch.stack(info["lambda_control/dual_lambda_center"])
                            )
                            lambda_late = accelerator.reduce(lambda_late, reduction="mean")
                            beta_before = beta_lambda.detach().clone()
                            with torch.no_grad():
                                if lambda_dual_smooth_barrier:
                                    if lambda_late_ema is None:
                                        lambda_late_ema = lambda_late.detach().clone()
                                    else:
                                        lambda_late_ema.mul_(
                                            1.0 - lambda_control_config.dual_ema_gamma
                                        ).add_(
                                            lambda_control_config.dual_ema_gamma
                                            * lambda_late.detach()
                                        )
                                    dual_violation_for_update = (
                                        lambda_late_ema
                                        - lambda_control_config.budget_tau
                                        - lambda_control_config.dual_slack
                                    )
                                else:
                                    dual_violation_for_update = (
                                        lambda_late - lambda_control_config.budget_tau
                                    )
                                beta_lambda.add_(
                                    lambda_control_config.dual_lr
                                    * dual_violation_for_update
                                )
                                beta_lambda.clamp_(
                                    min=0.0,
                                    max=lambda_control_config.dual_beta_max,
                                )
                            dual_update_info = {
                                "lambda_control/dual_lambda_late": lambda_late.detach(),
                                "lambda_control/dual_lambda_late_ema": (
                                    lambda_late.detach()
                                    if lambda_late_ema is None
                                    else lambda_late_ema.detach().clone()
                                ),
                                "lambda_control/dual_update_violation": (
                                    dual_violation_for_update.detach().clone()
                                ),
                                "lambda_control/dual_beta_before_update": beta_before,
                                "lambda_control/dual_beta_after_update": beta_lambda.detach().clone(),
                            }
                        info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                        info = accelerator.reduce(info, reduction="mean")
                        info.update(dual_update_info)
                        info.update({"epoch": epoch, "inner_epoch": inner_epoch})
                        # Budget-enforced variant: stop reusing the sampled batch once the
                        # mean late-step path variance of this update exceeds tau.
                        if lambda_reuse_stop_enabled and phase0_enabled:
                            late_start = int(lambda_control_config.late_start_step)
                            late_lambdas = [
                                info[f"{phase0_config.log_prefix}/timestep_{t:02d}/lambda_center"]
                                for t in range(late_start, num_train_timesteps)
                                if f"{phase0_config.log_prefix}/timestep_{t:02d}/lambda_center" in info
                            ]
                            if late_lambdas:
                                late_lambda_total = torch.stack(late_lambdas).sum()
                                late_budget = late_lambda_total.new_tensor(
                                    float(lambda_control_config.budget_tau)
                                    * len(late_lambdas)
                                )
                                lambda_reuse_violation = late_lambda_total - late_budget
                                info["lambda_control/inner_early_stop_late_lambda"] = (
                                    late_lambda_total.detach()
                                )
                                info["lambda_control/inner_early_stop_budget"] = (
                                    late_budget.detach()
                                )
                                info["lambda_control/inner_early_stop_violation"] = (
                                    lambda_reuse_violation.detach()
                                )
                                if lambda_reuse_violation.item() > 0:
                                    lambda_stop_reuse = True
                                    info["lambda_control/inner_early_stop_triggered"] = (
                                        late_lambda_total.new_tensor(1.0)
                                    )
                                else:
                                    info["lambda_control/inner_early_stop_triggered"] = (
                                        late_lambda_total.new_tensor(0.0)
                                    )
                        if accelerator.is_main_process:
                            wandb.log(info, step=global_step)
                            if metrics_jsonl_path:
                                write_metrics_jsonl(
                                    metrics_jsonl_path,
                                    {"global_step": global_step, **latest_reward_info, **info},
                                )
                        global_step += 1
                        if save_steps > 0 and global_step % save_steps == 0:
                            accelerator.wait_for_everyone()
                            if accelerator.is_main_process:
                                save_ckpt(
                                    config.save_dir,
                                    transformer,
                                    global_step,
                                    accelerator,
                                    ema,
                                    transformer_trainable_parameters,
                                    config,
                                )
                        info = defaultdict(list)
                        if lambda_stop_reuse:
                            break
                if config.train.ema:
                    ema.step(transformer_trainable_parameters, global_step)
            # make sure we did an optimization step at the end of the inner epoch
            # assert accelerator.sync_gradients
        
        epoch+=1

    if config.save_freq > 0:
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            save_ckpt(
                config.save_dir,
                transformer,
                global_step,
                accelerator,
                ema,
                transformer_trainable_parameters,
                config,
            )
        
if __name__ == "__main__":
    app.run(main)
