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
from diffusers import FluxPipeline
from diffusers.utils.torch_utils import is_compiled_module
from transformers.integrations.deepspeed import (
    is_deepspeed_zero3_enabled,
    set_hf_deepspeed_config,
    unset_hf_deepspeed_config,
)
import numpy as np
import flow_grpo.rewards
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.flux_pipeline_with_logprob_fast import pipeline_with_logprob
from flow_grpo.diffusers_patch.sd3_sde_with_logprob import sde_step_with_logprob
from flow_grpo.diffusers_patch.train_dreambooth_lora_flux import encode_prompt
from flow_grpo.phase0_diagnostics import add_prefixed_metrics, lambda_components_from_mean_delta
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
        prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt(
            text_encoders, tokenizers, prompt, max_sequence_length
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
        text_ids = text_ids.to(device)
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

        
def compute_log_prob(transformer, pipeline, sample, j, config, return_sqrt_dt=False):
    packed_noisy_model_input = sample["latents"][:, j]
    device = packed_noisy_model_input.device
    dtype = packed_noisy_model_input.dtype
    transformer_for_attr = transformer.module if hasattr(transformer, "module") else transformer
    guidance_embeds_enabled = bool(
        getattr(getattr(transformer_for_attr, "config", None), "guidance_embeds", False)
    )
    if guidance_embeds_enabled:
        guidance = torch.tensor([config.sample.guidance_scale], device=device)
        guidance = guidance.expand(packed_noisy_model_input.shape[0])
    else:
        guidance = None

    # Predict the noise residual
    model_pred = transformer(
        hidden_states=packed_noisy_model_input,
        timestep=sample["timesteps"][:, j] / 1000,
        guidance=guidance,
        pooled_projections=sample["pooled_prompt_embeds"],
        encoder_hidden_states=sample["prompt_embeds"],
        txt_ids= torch.zeros(sample["prompt_embeds"].shape[1], 3).to(device=device, dtype=dtype),
        img_ids=sample["image_ids"][0],
        return_dict=False,
    )[0]
    # compute the log prob of next_latents given latents under the current model
    should_return_sqrt_dt = config.rationorm or return_sqrt_dt
    step_outputs = sde_step_with_logprob(
        pipeline.scheduler,
        model_pred.float(),
        sample["timesteps"][:, j],
        sample["latents"][:, j].float(),
        prev_sample=sample["next_latents"][:, j].float(),
        noise_level=config.sample.noise_level,
        sde_type=config.sample.sde_type,
        return_sqrt_dt=should_return_sqrt_dt,
    )
    if should_return_sqrt_dt:
        prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt = step_outputs
        return prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt
    prev_sample, log_prob, prev_sample_mean, std_dev_t = step_outputs
    return prev_sample, log_prob, prev_sample_mean, std_dev_t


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
    elif mode in ("target_var", "target_var_adaptive"):
        target_var = log_ratio.new_tensor(float(target_logratio_var)).clamp_min(eps)
        if mode == "target_var_adaptive":
            budget = log_ratio.new_tensor(float(lambda_budget_target)).clamp_min(eps)
            shrink = (budget / (lambda_center.clamp_min(0.0) + eps)).clamp(max=1.0)
            target_var = target_var * shrink
        target_std = torch.sqrt(target_var)
        z = (log_ratio + 0.5 * lambda_center) / torch.sqrt(
            lambda_var.clamp_min(0.0) + eps
        )
        normalized_logit = target_std * z - 0.5 * target_var
        variance_floor = log_ratio.new_tensor(
            max(float(eps), float(target_logratio_var) * 1e-6)
        )
        ratio_logit = torch.where(
            lambda_var > variance_floor,
            normalized_logit,
            log_ratio + 0.5 * lambda_center,
        )
    else:
        raise ValueError(f"Unknown analytic lambda-Norm mode: {mode}")

    ratio = torch.exp(ratio_logit)
    with torch.no_grad():
        metrics = {
            "norm_lambda_center": lambda_center.float().mean(),
            "norm_lambda_center_per_sample": lambda_center.detach().float(),
            "norm_lambda_var": lambda_var.float().mean(),
            "norm_log_ratio_mean": ratio_logit.detach().float().mean(),
            "norm_log_ratio_std": ratio_logit.detach().float().std(unbiased=False),
            "norm_ratio_mean": ratio.detach().float().mean(),
        }
    return ratio, metrics


def lambda_gradient_weight(lambda_center, lambda_control_config):
    """Damp-only weight w_k = min(1, sqrt(tau / lambda_k)) for the per-step loss."""
    tau = lambda_center.new_tensor(float(lambda_control_config.budget_tau)).clamp_min(
        lambda_control_config.eps
    )
    lambda_center = lambda_center.detach().clamp_min(0.0)
    weight = torch.sqrt(
        tau / lambda_center.clamp_min(lambda_control_config.eps)
    ).clamp(max=1.0)
    return weight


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


def eval(
    pipeline,
    test_dataloader,
    text_encoders,
    tokenizers,
    config,
    accelerator,
    global_step,
    reward_fn,
    executor,
    autocast,
    num_train_timesteps,
    ema,
    transformer_trainable_parameters,
    use_wandb,
):
    if config.train.ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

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
        with autocast():
            with torch.no_grad():
                images, _, _, _, _, _, _, _ = pipeline_with_logprob(
                    pipeline,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.eval_guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution, 
                    noise_level=0,
                    sde_window_size=0,
                    sde_type=config.sample.sde_type,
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
    if accelerator.is_main_process and use_wandb:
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

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    if config.sample.sde_window_size > 0:
        num_train_timesteps = config.sample.sde_window_size
    else:
        num_train_timesteps = config.sample.num_steps - 1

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
    use_wandb = bool(getattr(config, "use_wandb", False))
    if accelerator.is_main_process and use_wandb:
        wandb.init(project=config.run_project)
        # accelerator.init_trackers(
        #     project_name="flow-grpo",
        #     config=config.to_dict(),
        #     init_kwargs={"wandb": {"name": config.run_name}},
        # )
    logger.info(f"\n{config}")

    # set seed (device_specific is very important to get different prompts on different devices)
    set_seed(config.seed, device_specific=True)

    # Resolve inference dtype before model loading so Flux weights are materialized
    # directly in the intended precision (avoids fp32->bf16 peak-memory spikes).
    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    # load scheduler, tokenizer and models.
    pipeline = FluxPipeline.from_pretrained(
        config.pretrained.model,
        torch_dtype=inference_dtype,
        low_cpu_mem_usage=True,
    )
    # freeze parameters of models to save more memory
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2]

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

    # For mixed precision training we cast all non-trainable weights to the
    # selected inference dtype.
    pipeline.vae.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    
    pipeline.transformer.to(accelerator.device)

    if bool(getattr(config, "activation_checkpointing", False)):
        pipeline.transformer.enable_gradient_checkpointing()

    if config.use_lora:
        # Set correct lora layers
        target_modules = [
            "attn.to_k",
            "attn.to_q",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "ff.net.0.proj",
            "ff.net.2",
            "ff_context.net.0.proj",
            "ff_context.net.2",
        ]
        transformer_lora_config = LoraConfig(
            r=64,
            lora_alpha=128,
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
            # Keep sampling synchronous: the training loop mutates
            # train_sampler.epoch before each next(train_iter) call.
            num_workers=0,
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
            # Keep sampling synchronous: the training loop mutates
            # train_sampler.epoch before each next(train_iter) call.
            num_workers=0,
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

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    # initialize stat tracker
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    # for some reason, autocast is necessary for non-lora training but for lora training it isn't necessary and it uses
    # more memory
    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast
    # autocast = accelerator.autocast

    # for deepspeed zero
    if accelerator.state.deepspeed_plugin:
        accelerator.state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = config.sample.train_batch_size
    # prepare prompt and reward fn
    if is_deepspeed_zero3_enabled():
        # Using deepspeed zero3 will cause the model parameter `weight.shape` to be empty.
        unset_hf_deepspeed_config()
        reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        eval_reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        set_hf_deepspeed_config(accelerator.state.deepspeed_plugin.dschf)
    else:
        reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        eval_reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
    
    # The custom training batch sampler already shards by rank and is mutated
    # before every sample batch. Do not wrap it with Accelerator, otherwise
    # set_epoch() no longer reaches the iterator that serves training prompts.
    transformer, optimizer, test_dataloader = accelerator.prepare(
        transformer, optimizer, test_dataloader
    )
    # executor to perform callbacks asynchronously. this is beneficial for the llava callbacks which makes a request to a
    # remote server running llava inference.
    executor = futures.ThreadPoolExecutor(max_workers=8)
    lambda_control_config = config.lambda_control
    lambda_control_enabled = bool(getattr(lambda_control_config, "enabled", False))
    lambda_norm_enabled = bool(
        lambda_control_enabled and getattr(lambda_control_config, "norm_enabled", False)
    )
    lambda_grad_weight_enabled = bool(
        lambda_norm_enabled
        and getattr(lambda_control_config, "use_lambda_gradient_weight", False)
    )
    lambda_reuse_stop_enabled = bool(
        lambda_control_enabled
        and getattr(lambda_control_config, "reuse_stop_enabled", False)
    )
    metrics_config = getattr(config, "metrics", None)
    metrics_jsonl_path = None
    if metrics_config and metrics_config.local_jsonl:
        metrics_jsonl_path = os.path.join(
            config.save_dir, config.run_name, metrics_config.filename
        )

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
    latest_reward_info = {}
    max_train_steps = int(getattr(config, "max_train_steps", 0) or 0)
    save_steps = int(getattr(config, "save_steps", 0) or 0)

    while epoch < config.num_epochs and (
        max_train_steps <= 0 or global_step < max_train_steps
    ):
        #################### EVAL ####################
        pipeline.transformer.eval()
        if config.eval_freq > 0 and epoch % config.eval_freq == 0 and epoch > 0:
            eval(
                pipeline,
                test_dataloader,
                text_encoders,
                tokenizers,
                config,
                accelerator,
                global_step,
                eval_reward_fn,
                executor,
                autocast,
                num_train_timesteps,
                ema,
                transformer_trainable_parameters,
                use_wandb,
            )
        if (
            save_steps <= 0
            and config.save_freq > 0
            and epoch % config.save_freq == 0
            and epoch > 0
            and accelerator.is_main_process
        ):
            save_ckpt(config.save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config)

        #################### SAMPLING ####################
        pipeline.transformer.eval()
        samples = []
        prompts = []
        prompt_reward_records = []
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            # Recreate the iterator after set_epoch so Accelerate/DataLoader
            # cannot serve a batch queued under the previous sampler epoch.
            prompts, prompt_metadata = next(iter(train_dataloader))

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
                    (
                        images,
                        latents,
                        image_ids,
                        text_ids,
                        log_probs,
                        timesteps,
                        timestep_indices,
                        prev_sample_mean,
                    ) = pipeline_with_logprob(
                        pipeline,
                        prompt_embeds=prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        output_type="pt",
                        height=config.resolution,
                        width=config.resolution, 
                        noise_level=config.sample.noise_level,
                        generator=generator,
                        sde_window_size=config.sample.sde_window_size,
                        sde_window_range=config.sample.sde_window_range,
                        sde_type=config.sample.sde_type,
                )

            latents = torch.stack(latents, dim=1)  # (batch_size, num_steps + 1, 16, 96, 96)
            log_probs = torch.stack(log_probs, dim=1)  # shape after stack (batch_size, num_steps)
            prev_sample_mean = torch.stack(prev_sample_mean, dim=1)

            timesteps = torch.stack(timesteps).unsqueeze(0).repeat(config.sample.train_batch_size, 1)  # shape after stack (batch_size, num_steps)
            timestep_indices = torch.stack(timestep_indices).unsqueeze(0).repeat(config.sample.train_batch_size, 1)

            # compute rewards asynchronously
            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=True)
            # yield to to make sure reward computation starts
            time.sleep(0)

            samples.append(
                {
                    "prompt_ids": prompt_ids,
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "image_ids": image_ids.unsqueeze(0).repeat(len(prompt_ids),1,1),
                    "timesteps": timesteps,
                    "timestep_indices": timestep_indices,
                    "latents": latents[
                        :, :-1
                    ],  # each entry is the latent before timestep t
                    "next_latents": latents[
                        :, 1:
                    ],  # each entry is the latent after timestep t
                    "prev_sample_mean": prev_sample_mean,
                    "log_probs": log_probs,
                    "rewards": rewards,
                    "debug_prompts": prompts,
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
            debug_prompts = sample.pop("debug_prompts")
            if accelerator.is_main_process:
                avg_rewards = rewards.get("avg", [])
                prompt_reward_records.extend(
                    [
                        {"prompt": prompt, "reward": float(reward)}
                        for prompt, reward in zip(debug_prompts, avg_rewards)
                    ]
                )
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

        if epoch % 10 == 0 and accelerator.is_main_process and use_wandb:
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
                    pil.save(os.path.join(tmpdir, f"{idx}.jpg"))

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
        if accelerator.is_main_process and use_wandb:
            wandb.log(
                {
                    "epoch": epoch,
                    **latest_reward_info,
                },
                step=global_step,
            )
        if accelerator.is_main_process and metrics_jsonl_path:
            write_metrics_jsonl(
                metrics_jsonl_path,
                {
                    "event": "sample_rewards",
                    "global_step": global_step,
                    "epoch": epoch,
                    **latest_reward_info,
                    "prompt_rewards": prompt_reward_records,
                },
            )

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

            if accelerator.is_main_process and use_wandb:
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

        total_batch_size, num_timesteps = samples["timesteps"].shape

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
                if lambda_stop_reuse:
                    break
                if max_train_steps > 0 and global_step >= max_train_steps:
                    break
                train_timesteps = [step_index  for step_index in range(num_train_timesteps)]
                for j in tqdm(
                    train_timesteps,
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not accelerator.is_local_main_process,
                ):
                    if max_train_steps > 0 and global_step >= max_train_steps:
                        break
                    with accelerator.accumulate(transformer):
                        with autocast():
                            need_sqrt_dt = config.rationorm or lambda_norm_enabled
                            log_prob_outputs = compute_log_prob(
                                transformer,
                                pipeline,
                                sample,
                                j,
                                config,
                                return_sqrt_dt=need_sqrt_dt,
                            )
                            if need_sqrt_dt:
                                (
                                    prev_sample,
                                    log_prob,
                                    prev_sample_mean,
                                    std_dev_t,
                                    sqrt_dt,
                                ) = log_prob_outputs
                            else:
                                (
                                    prev_sample,
                                    log_prob,
                                    prev_sample_mean,
                                    std_dev_t,
                                ) = log_prob_outputs
                            if config.train.beta > 0:
                                with torch.no_grad():
                                    transformer_for_adapter = (
                                        transformer.module
                                        if hasattr(transformer, "module")
                                        else transformer
                                    )
                                    disable_adapter_ctx = (
                                        transformer_for_adapter.disable_adapter
                                        if hasattr(transformer_for_adapter, "disable_adapter")
                                        else contextlib.nullcontext
                                    )
                                    with disable_adapter_ctx():
                                        ref_outputs = compute_log_prob(
                                            transformer, pipeline, sample, j, config
                                        )
                                        prev_sample_mean_ref = ref_outputs[2]

                        # grpo logic
                        advantages = torch.clamp(
                            sample["advantages"][:, j],
                            -config.train.adv_clip_max,
                            config.train.adv_clip_max,
                        )
                        log_ratio = log_prob - sample["log_probs"][:, j]
                        lambda_norm_weight = None
                        if lambda_norm_enabled:
                            ratio, lambda_metrics = analytic_lambda_normalized_ratio(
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
                            lambda_center_per_sample = lambda_metrics.pop(
                                "norm_lambda_center_per_sample"
                            )
                            if "timestep_indices" in sample:
                                global_timestep_index = sample["timestep_indices"][:, j].to(
                                    lambda_center_per_sample.device
                                )
                                late_global_mask = (
                                    global_timestep_index
                                    >= int(lambda_control_config.late_start_step)
                                )
                                if late_global_mask.any():
                                    lambda_metrics[
                                        "norm_global_late_lambda_center"
                                    ] = lambda_center_per_sample[late_global_mask].mean()
                                    lambda_metrics["norm_global_late_fraction"] = (
                                        late_global_mask.float().mean()
                                    )
                            if lambda_grad_weight_enabled:
                                lambda_norm_weight = lambda_gradient_weight(
                                    lambda_metrics["norm_lambda_center"],
                                    lambda_control_config,
                                )
                                lambda_metrics["norm_lambda_gradient_weight"] = (
                                    lambda_norm_weight.detach().float()
                                )
                            add_prefixed_metrics(
                                info,
                                lambda_metrics,
                                f"{lambda_control_config.log_prefix}/timestep_{j:02d}",
                            )
                        elif config.rationorm:
                            sigma_t = std_dev_t.mean()
                            ratio_scale = sqrt_dt.mean() * sigma_t
                            reduce_dims = tuple(range(1, prev_sample_mean.ndim))
                            ratio_mean_bias = (
                                prev_sample_mean - sample["prev_sample_mean"][:, j]
                            ).pow(2).mean(dim=reduce_dims)
                            ratio_mean_bias = ratio_mean_bias / (
                                2 * ratio_scale.clamp_min(lambda_control_config.eps).pow(2)
                            )
                            ratio = torch.exp((log_ratio + ratio_mean_bias) * ratio_scale)
                            info["rationorm/ratio_mean"].append(
                                ratio.detach().float().mean()
                            )
                            info["rationorm/ratio_scale"].append(
                                ratio_scale.detach().float()
                            )
                            info["rationorm/mean_bias"].append(
                                ratio_mean_bias.detach().float().mean()
                            )
                        else:
                            ratio = torch.exp(log_ratio)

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
                            policy_loss = policy_loss / (sqrt_dt.mean() ** 2)
                        if config.train.beta > 0:
                            kl_loss = ((prev_sample_mean - prev_sample_mean_ref) ** 2).mean(dim=(1,2), keepdim=True) / (2 * std_dev_t ** 2)
                            kl_loss = torch.mean(kl_loss)
                            loss = policy_loss + config.train.beta * kl_loss
                        else:
                            loss = policy_loss

                        info["approx_kl"].append(
                            0.5
                            * torch.mean((log_prob - sample["log_probs"][:, j]) ** 2)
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
                        info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                        info = accelerator.reduce(info, reduction="mean")
                        info.update({"epoch": epoch, "inner_epoch": inner_epoch})
                        # Stop reusing the sampled batch once the mean late-step path
                        # variance of this update exceeds tau.
                        if lambda_reuse_stop_enabled and lambda_norm_enabled:
                            late_lambdas = [
                                info[f"{lambda_control_config.log_prefix}/timestep_{t:02d}/norm_global_late_lambda_center"]
                                for t in range(num_train_timesteps)
                                if f"{lambda_control_config.log_prefix}/timestep_{t:02d}/norm_global_late_lambda_center"
                                in info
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
                                info["lambda_control/inner_early_stop_global_start"] = (
                                    late_lambda_total.new_tensor(
                                        float(lambda_control_config.late_start_step)
                                    )
                                )
                                info["lambda_control/inner_early_stop_late_count"] = (
                                    late_lambda_total.new_tensor(float(len(late_lambdas)))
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
                        if accelerator.is_main_process and use_wandb:
                            wandb.log(info, step=global_step)
                        if accelerator.is_main_process and metrics_jsonl_path:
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
        
if __name__ == "__main__":
    app.run(main)
