import os
from pathlib import Path


def local_model_or_repo(repo_id):
    """Use a local copy under $FLOW_GRPO_HF_CACHE when present, otherwise the repo id."""
    if not os.environ.get("FLOW_GRPO_HF_CACHE"):
        return repo_id
    root = Path(os.environ["FLOW_GRPO_HF_CACHE"])
    candidate = root / repo_id.split("/")[-1]
    if not candidate.exists():
        return repo_id

    has_config = (candidate / "config.json").exists()
    has_weights = any(candidate.glob("*.safetensors")) or (candidate / "pytorch_model.bin").exists()
    if has_config and has_weights:
        return str(candidate)
    return repo_id


DEFAULT_BASE_MODELS = {
    "sd3": ("SD35_MODEL", "stabilityai/stable-diffusion-3.5-medium"),
    "flux": ("FLUX_MODEL", "black-forest-labs/FLUX.1-dev"),
}


def default_base_model(pipeline):
    """Base model of a pipeline: $SD35_MODEL / $FLUX_MODEL, else the public model id."""
    env_name, repo_id = DEFAULT_BASE_MODELS[pipeline]
    return os.environ.get(env_name, repo_id)


def describe_model_path(path):
    """Absolute path for a local model directory, the id itself for a Hub model."""
    return str(Path(path).resolve()) if Path(path).exists() else path
