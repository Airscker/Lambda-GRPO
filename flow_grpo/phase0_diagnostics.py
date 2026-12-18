import torch


def _mean_square_per_sample(x):
    return x.pow(2).mean(dim=tuple(range(1, x.ndim)))


def lambda_components_from_mean_delta(mean_delta, transition_std, logprob_reduction="mean", eps=1e-12):
    """Return center and variance lambdas matching the log-prob reduction.

    The SD3 training code uses mean-reduced Gaussian log-probs over latent
    dimensions. Under that convention, the mean shift is controlled by mean(a^2),
    while the stochastic variance is controlled by sum(a^2) / D^2.
    """
    a2 = (mean_delta / transition_std.clamp_min(eps)).pow(2)
    dims = tuple(range(1, a2.ndim))

    if logprob_reduction == "sum":
        lambda_sum = a2.sum(dim=dims)
        return lambda_sum, lambda_sum
    if logprob_reduction == "mean":
        dimension = 1
        for size in a2.shape[1:]:
            dimension *= size
        lambda_center = a2.mean(dim=dims)
        lambda_var = a2.sum(dim=dims) / float(dimension * dimension)
        return lambda_center, lambda_var

    raise ValueError(f"Unknown logprob reduction: {logprob_reduction}")


def effective_sample_size_from_log_weights(log_weights):
    """Return ESS / n using a numerically stable normalization."""
    if log_weights.numel() == 0:
        return log_weights.new_tensor(0.0)

    shifted = log_weights - log_weights.max()
    weights = torch.exp(shifted)
    ess = weights.sum().pow(2) / weights.pow(2).sum().clamp_min(1e-12)
    return ess / log_weights.numel()


def per_timestep_ratio_diagnostics(
    log_ratio,
    prev_sample_mean,
    old_prev_sample_mean,
    std_dev_t,
    sqrt_dt,
    ratio_clamp=20.0,
    logprob_reduction="mean",
):
    """Compute Phase 0 scalar diagnostics for one timestep.

    The training code averages Gaussian log-probability over latent dimensions,
    so the lambda proxy below follows the same convention.
    """
    with torch.no_grad():
        log_ratio = log_ratio.detach().float()
        mean_delta = prev_sample_mean.detach().float() - old_prev_sample_mean.detach().float()
        transition_std = (std_dev_t.detach().float() * sqrt_dt.detach().float()).clamp_min(1e-12)
        transition_var = transition_std.pow(2)

        drift_displacement = _mean_square_per_sample(mean_delta)
        lambda_center, lambda_var = lambda_components_from_mean_delta(
            mean_delta,
            transition_std,
            logprob_reduction=logprob_reduction,
        )
        lambda_center_var = lambda_center.var(unbiased=False)
        lambda_total_var = lambda_var.mean() + 0.25 * lambda_center_var
        transition_kl = 0.5 * lambda_center
        ratio = torch.exp(log_ratio.clamp(-ratio_clamp, ratio_clamp))

        return {
            "log_ratio_mean": log_ratio.mean(),
            "log_ratio_std": log_ratio.std(unbiased=False),
            "log_ratio_var": log_ratio.var(unbiased=False),
            "log_ratio_median": log_ratio.median(),
            "ratio_mean": ratio.mean(),
            "ratio_std": ratio.std(unbiased=False),
            "ratio_median": ratio.median(),
            "pred_log_ratio_mean": (-0.5 * lambda_center).mean(),
            "pred_log_ratio_var": lambda_var.mean(),
            "pred_log_ratio_total_var": lambda_total_var,
            "lambda_proxy": lambda_center.mean(),
            "lambda_center": lambda_center.mean(),
            "lambda_var": lambda_var.mean(),
            "lambda_center_var": lambda_center_var,
            "lambda_total_var": lambda_total_var,
            "transition_kl": transition_kl.mean(),
            "drift_displacement": drift_displacement.mean(),
            "transition_std": transition_std.mean(),
            "transition_var": transition_var.mean(),
            "ess_step": effective_sample_size_from_log_weights(log_ratio),
        }


def add_prefixed_metrics(info, metrics, prefix):
    for key, value in metrics.items():
        info[f"{prefix}/{key}"].append(value)
