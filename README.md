# λ-Controlled GRPO

Code for ICLR 2027 Paper: *[λ-Controlled GRPO: Turning Flow-Matching Ratio Instability into a Budgeted Resource](https://arxiv.org/abs/2609.22041v1)*.

The repository trains LoRA adapters of Stable Diffusion 3.5 Medium and FLUX.1-dev with
GRPO, and includes everything needed to rerun the paper's experiments:

- the path-variance (λ) diagnostics and the tiny-SD3 law audit;
- λ-Controlled GRPO, which combines the calibrated importance ratio (LambdaNorm-T) with
  damp-only λ-gradient weighting;
- the baselines: Flow-GRPO, RatioNorm (GRPO-Guard), the primal-dual λ budget, and
  DiffusionNFT;
- the matched ablation, the budget-enforced variant, the evaluation protocol, and the
  analysis and figure scripts.

The code is built on [Flow-GRPO](https://github.com/yifan123/flow_grpo) and includes the
ratio normalization of GRPO-Guard.

## Contents

1. [Installation](#1-installation)
2. [Models](#2-models)
3. [Data](#3-data)
4. [Rewards](#4-rewards)
5. [Method and configuration](#5-method-and-configuration)
6. [Experiments](#6-experiments)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Analysis and figures](#8-analysis-and-figures)
9. [Repository layout](#9-repository-layout)
10. [License](#10-license)

## 1. Installation

You need Python 3.10 and a CUDA GPU. Every SD3.5 and FLUX run uses one 48 GB GPU.

```bash
conda create -n lambda_grpo python=3.10 -y
conda activate lambda_grpo
pip install -e ".[ocr]"
```

`setup.py` pins the versions the experiments used: `torch` 2.6.0, `diffusers` 0.33.1,
`transformers` 4.40.0, `accelerate` 1.4.0, `peft` 0.10.0, `paddlepaddle` 2.6.2 and
`paddleocr` 2.9.1. Run every command below from the repository root.

## 2. Models

| Model | Used for | Default location |
|---|---|---|
| `hf-internal-testing/tiny-sd3-pipe` | tiny-SD3 law audit and stress test | Hugging Face Hub |
| `stabilityai/stable-diffusion-3.5-medium` | SD3.5 experiments | Hub, or `$SD35_MODEL` |
| `black-forest-labs/FLUX.1-dev` | FLUX experiments | Hub, or `$FLUX_MODEL` |
| `yuvalkirstain/PickScore_v1`, `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | PickScore reward | Hub |

SD3.5 Medium and FLUX.1-dev are gated on the Hub, so accept their licenses and run
`huggingface-cli login` first. To use local copies instead, set
`SD35_MODEL=/path/to/stable-diffusion-3.5-medium` and `FLUX_MODEL=/path/to/FLUX.1-dev`.
Both the trainers and the evaluators read these variables.

## 3. Data

The prompt sets come from the Flow-GRPO repository. The script below copies them into
`dataset/`, checks their SHA-256 digests, and regenerates every split the experiments use:

```bash
git clone https://github.com/yifan123/flow_grpo /path/to/flow_grpo
python scripts/prepare_data.py --flow-grpo-root /path/to/flow_grpo
```

| Path | Contents |
|---|---|
| `dataset/ocr/{train,test}.txt` | hard-OCR prompts |
| `dataset/pickscore_sfw/{train,test}.txt` | PickScore prompts |
| `dataset/geneval/{train,test}_metadata.jsonl` | GenEval prompts |
| `dataset/pickscore/{train,test}.txt` | prompts of the tiny-SD3 runs |
| `dataset/pickscore_sfw_trainval_seed20260519/` | PickScore training prompts minus 256 validation prompts, plus the 1,024 test prompts |
| `dataset/splits/ocr_*_indices.txt` | OCR test set split into validation (256 prompts), its 64-prompt tuning subset, and test (762 prompts) |
| `dataset/splits/geneval_*_indices.txt` | GenEval test set split into validation (64 prompts, which also serve as the tuning subset) and test (2,148 prompts) |
| `dataset/nft/{ocr,pickscore}/` | the same training prompts, laid out for DiffusionNFT |

Every split is a fixed function of the source files and a seed, so the script fails if
any generated file differs from the one the experiments used.

## 4. Rewards

**PickScore** runs in the training process.

**OCR** uses PaddleOCR on the CPU. Whenever a CUDA device is visible, the scorer starts a
child process with no GPU visible and scores there, because PaddlePaddle can crash in a
process that sees a CUDA device. Its models download on first use to
`~/.cache/flow_grpo/paddleocr`; set `FLOW_GRPO_OCR_CACHE` to change that location.

**GenEval** is scored by the Flow-GRPO reward server
([yifan123/reward-server](https://github.com/yifan123/reward-server)). Install it in a
separate environment:

```bash
git clone https://github.com/yifan123/reward-server && cd reward-server
conda create -n geneval_reward python=3.10 -y && conda activate geneval_reward
pip install torch torchvision                       # match your CUDA version
pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/<cuda>/<torch>/index.html
pip install open_clip_torch gunicorn flask pillow requests
pip install -e ./mmdetection --no-build-isolation && pip install -e .
```

The server uses the `mmdetection` 2.x API, so it needs `mmcv-full` 1.x, not `mmcv` 2.x.

1. In `reward_server/gen_eval.py`, point the config and checkpoint paths at the
   Mask2Former files (`mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco`).
2. In `gunicorn.conf.py`, set `NUM_DEVICES = 1`.
3. Start the server:

```bash
gunicorn "app_geneval:create_app()" -c gunicorn.conf.py
```

The trainers and the GenEval evaluator send requests to `http://127.0.0.1:18085`; set
`GENEVAL_REWARD_URL` to use another address. The server must be running for any GenEval
training or evaluation.

## 5. Method and configuration

Configurations are `ml_collections` files, selected as `--config FILE:NAME`. You can
override any field on the command line, for example `--config.seed=43`.

| File | Contents |
|---|---|
| `config/base.py` | every option and its default |
| `config/sd35.py` | tiny-SD3 runs, the original SD3.5 single-GPU runs, LambdaNorm-T + dual runs |
| `config/flux.py` | FLUX.1-dev runs |
| `config/campaign.py` | campaign runs addressed by name (learning-rate screens, multi-seed runs, ablation) |
| `config/diffusionnft.py` | DiffusionNFT at the campaign scale (read by DiffusionNFT's trainer) |

λ-Controlled GRPO has two policy parameters: a clip radius ε and a per-path ESS retention
q. They fix every other scale (`apply_lambda_controlled_grpo` in `config/sd35.py`):

- target log-ratio variance: ν = ε²;
- path-variance budget: τ = −log(q) / |K_late|, where K_late is the sampler steps
  `late_start_step`, …, `num_steps − 1` (the last 5 of 10 steps);
- clip radius of the calibrated ratio: ε.

| Task | ε | q | ν | τ | Ratio mode |
|---|---|---|---|---|---|
| OCR | 0.2 | 0.95 | 0.04 | ≈ 0.0103 | `target_var` |
| PickScore | 0.1 | 0.99 | 0.01 | ≈ 0.0020 | `target_var_adaptive` (SD3.5); `target_var` (FLUX) |
| GenEval | 0.1 | 0.99 | 0.01 | ≈ 0.0020 | `target_var_adaptive` (SD3.5); `target_var` (FLUX) |

The `lambda_control` options are:

| Option | Effect |
|---|---|
| `enabled` | master switch for every option below |
| `norm_enabled`, `norm_mode` | analytic ratio: `center` is the centered ratio exp(log r + λ_center/2); `target_var` is LambdaNorm-T, calibrated to variance `target_logratio_var` (ν); `target_var_adaptive` additionally shrinks ν by min(1, τ/λ_center) per sample |
| `use_lambda_gradient_weight` | damp-only λ-gradient weight w_k = min(1, √(τ/λ_k)) on the per-step loss of every sampler step k (with `norm_enabled`) |
| `budget_tau`, `late_start_step` | τ and the first step of K_late |
| `reuse_stop_enabled` | budget enforcement: stop reusing a sampled batch once the late-step λ of an update exceeds τ |
| `dual_enabled` (+ `dual_*`) | primal-dual baseline: penalty β(Λ_late − τ), with β updated by dual ascent; `dual_smooth_barrier` switches to a smoothed hinge with an EMA multiplier update |
| `z_clip_enabled`, `z_clip` | λ-z clipping (law audit) |
| `use_score_scale_weight` | optional score-scale weight (ablation) |

`rationorm=True` selects the GRPO-Guard ratio normalization. With every option above off
and `rationorm=False`, the trainer is Flow-GRPO, with its averaged importance ratio. Set
`phase0.enabled=True` to log the per-timestep path-variance diagnostics (λ_center, λ_var,
log-ratio moments, ESS). Training metrics go to `<save_dir>/<run_name>_<timestamp>/metrics.jsonl`,
and LoRA checkpoints to `<save_dir>/checkpoints/checkpoint-<update>/lora`.

## 6. Experiments

### 6.1 Tiny-SD3 law audit and stress test

These runs use the JPEG-compressibility reward and the tiny SD3 pipeline, and run on any
GPU. The paper uses seeds 42, 43 and 44.

```bash
for seed in 42 43 44; do
  for name in tiny_sd3_audit_baseline tiny_sd3_audit_zclip \
              tiny_sd3_stress_rationorm tiny_sd3_stress_dual_tau008 tiny_sd3_stress_dual_tau010; do
    python scripts/train_sd3.py --config config/sd35.py:$name \
        --config.seed=$seed --config.save_dir=logs/tiny/$name-seed$seed
  done
done
```

The audit pair is `tiny_sd3_audit_baseline` (RatioNorm with diagnostics) and
`tiny_sd3_audit_zclip` (λ-z clipping). The stress test runs RatioNorm with a larger
learning rate and ten reuse passes, alone and with the primal-dual budget at τ = 0.08 or
τ = 0.10.

### 6.2 SD3.5 Medium, original single-GPU runs

These runs use fp16, 480 optimizer updates, and the per-method settings of the paper's
hyperparameter table.

```bash
python scripts/train_sd3.py --config config/sd35.py:ocr_rationorm
python scripts/train_sd3.py --config config/sd35.py:ocr_dual_tau010            # primal-dual baseline
python scripts/train_sd3.py --config config/sd35.py:ocr_dual_smooth_tau001     # smoothed primal-dual variant
python scripts/train_sd3.py --config config/sd35.py:ocr_lambda
python scripts/train_sd3.py --config config/sd35.py:pickscore_rationorm
python scripts/train_sd3.py --config config/sd35.py:pickscore_lambda
python scripts/train_sd3.py --config config/sd35.py:geneval_rationorm
python scripts/train_sd3.py --config config/sd35.py:geneval_lambda
```

The appendix runs are LambdaNorm-T with the primal-dual budget, with target variance
ν ∈ {0.01, 0.025, 0.04, 0.09} and the score-scale weight:

```bash
for name in ocr_lambdanorm_dual_nu001 ocr_lambdanorm_dual_nu0025 ocr_lambdanorm_dual_nu004 \
            ocr_lambdanorm_dual_nu009 ocr_lambdanorm_dual_nu004_scoreweight; do
  python scripts/train_sd3.py --config config/sd35.py:$name
done
```

To run another seed, add `--config.seed=S --config.save_dir=logs/NAME-seedS`. To
evaluate these runs, call the evaluators directly (section 7.2).

### 6.3 Campaign runs

The campaign scripts train and evaluate runs named
`BACKBONE-TASK-METHOD-BUDGET[-lrLR][-reuseN][-clipC][-seedS]` (see `config/campaign.py`),
one run per GPU. Every run uses bf16, deterministic algorithms, and checkpoints every 20
updates. Outputs go to `$CAMPAIGN_DIR`, which defaults to `logs/campaign`.

| Method | Meaning |
|---|---|
| `flow` | Flow-GRPO (averaged ratio, no normalization) |
| `rationorm` | RatioNorm (GRPO-Guard) |
| `lambda` | λ-Controlled GRPO (calibrated ratio, damp-only weighting) |
| `lambdacore` | ablation: centered ratio, no damping |
| `lambdacoredamp` | ablation: centered ratio, damping |
| `lambdanorm` | ablation: calibrated ratio, no damping |
| `lambdastop` | λ-Controlled GRPO with the budget enforced on each sampled batch |

```bash
export CAMPAIGN_DIR=$PWD/logs/campaign
python scripts/campaign/train.py RUN [RUN ...] --gpus 0,1,2,3        # train
python scripts/campaign/evaluate.py RUN [RUN ...] --gpus 0,1,2,3     # select checkpoint, test once
```

The SD3 trainer stops a run after 50 consecutive sampling epochs in which every group has
zero advantage, and writes `stall.json`. The stopped run counts as finished and is
evaluated on the checkpoints it saved.

#### Single-seed campaign (SD3.5 and FLUX × PickScore, OCR, GenEval)

Learning rates come from a 20-update screen at three values (section 7.1). Then train and
evaluate the selected full runs:

```bash
SCREENS=$(for b in sd35 flux; do for t in pickscore ocr geneval; do for m in flow rationorm lambda; do
  echo $b-$t-$m; done; done; done)
python scripts/campaign/screen_lr.py $SCREENS --gpus 0,1,2,3,4,5,6,7
FULL=$(python -c "import json,glob; print(' '.join(json.load(open(p))['full_run'] for p in sorted(glob.glob('$CAMPAIGN_DIR/eval/tuning/*/group_selection.json'))))")
python scripts/campaign/train.py $FULL --gpus 0,1,2,3,4,5,6,7
python scripts/campaign/evaluate.py $FULL --gpus 0,1,2,3,4,5,6,7
python scripts/analysis/summarize_single_seed.py
```

In this campaign, the `flow` runs keep the RatioNorm clip radius of their task. On OCR
and GenEval, the FLUX runs train a randomly placed window of two of the ten sampler steps
per trajectory.

#### Three-seed SD3.5 campaign, matched ablation, budget enforcement

The learning rates are fixed across seeds:

| Task | `flow` | `rationorm` | `lambda` and its ablation cells |
|---|---|---|---|
| PickScore | 6e-4 (clip 1e-4) | 3e-4 | 1e-4 |
| OCR | 5e-5 (clip 1e-4) | 5e-5 | 5e-5 |

The `rationorm` and λ-family rates are the seed-42 selections of the single-seed screen.
The Flow-GRPO rate comes from its own screen at clip radius 1e-4:

```bash
python scripts/campaign/screen_lr.py sd35-pickscore-flow-clip0.0001 sd35-ocr-flow-clip0.0001 --gpus 0,1,2,3,4,5
```

The runs of the campaign are:

```bash
RUNS=""
for s in 42 43 44; do
  RUNS="$RUNS sd35-pickscore-flow-full-lr0.0006-clip0.0001-seed$s sd35-ocr-flow-full-lr0.00005-clip0.0001-seed$s"
  RUNS="$RUNS sd35-pickscore-rationorm-full-lr0.0003-seed$s sd35-ocr-rationorm-full-lr0.00005-seed$s"
  for m in lambda lambdacore lambdacoredamp lambdanorm; do
    RUNS="$RUNS sd35-pickscore-$m-full-lr0.0001-seed$s sd35-ocr-$m-full-lr0.00005-seed$s"
  done
  RUNS="$RUNS sd35-ocr-lambdastop-full-lr0.00005-seed$s"
done
python scripts/campaign/train.py $RUNS --gpus 0,1,2,3,4,5,6,7
python scripts/campaign/evaluate.py $RUNS --gpus 0,1,2,3,4,5,6,7
python scripts/analysis/summarize_multi_seed.py
```

#### DiffusionNFT at the campaign scale

DiffusionNFT is trained with its own code ([NVlabs/DiffusionNFT](https://github.com/NVlabs/DiffusionNFT),
commit `cbb14f8`), using `config/diffusionnft.py` and the campaign prompts. Install
DiffusionNFT's requirements in the same environment, then:

```bash
git clone https://github.com/NVlabs/DiffusionNFT /path/to/DiffusionNFT
git -C /path/to/DiffusionNFT checkout cbb14f8
python scripts/diffusionnft/patch_diffusionnft.py /path/to/DiffusionNFT    # OCR worker, PickScore loader
export NFT_ROOT=/path/to/DiffusionNFT
```

The protocol has three steps:

1. Train one full-budget run per learning rate in {1e-4, 3e-4, 1e-3} at seed 42. Screen
   each run's checkpoints at evaluation guidance 1.0 and 4.5, and confirm the best
   (checkpoint, guidance) pair on validation.
2. Choose the learning rate with the best validation score, then evaluate that run once
   on test.
3. Train seeds 43 and 44 at the chosen learning rate, and evaluate them at the chosen
   guidance.

```bash
for t in pickscore ocr; do
  LR_RUNS="sd35-$t-nft-full-lr0.0001-seed42 sd35-$t-nft-full-lr0.0003-seed42 sd35-$t-nft-full-lr0.001-seed42"
  python scripts/campaign/train.py $LR_RUNS --gpus 0,1,2
  python scripts/campaign/evaluate.py $LR_RUNS --guidance-scales 1.0 4.5 --no-test --gpus 0,1,2
  python scripts/campaign/select_by_validation.py $LR_RUNS       # prints the selected run, LR and guidance
done
# for each task, with the printed learning rate LR and guidance G:
python scripts/campaign/evaluate.py sd35-TASK-nft-full-lrLR-seed42 --guidance-scales G
python scripts/campaign/train.py sd35-TASK-nft-full-lrLR-seed43 sd35-TASK-nft-full-lrLR-seed44 --gpus 0,1
python scripts/campaign/evaluate.py sd35-TASK-nft-full-lrLR-seed43 sd35-TASK-nft-full-lrLR-seed44 --guidance-scales G --gpus 0,1
```

A DiffusionNFT training run needs nearly a whole 48 GB GPU. `summarize_multi_seed.py`
includes the DiffusionNFT runs.

### 6.4 FLUX.1-dev with fixed settings

`config/flux.py` defines the FLUX runs with fixed learning rates
(`{pickscore,ocr,geneval}_{rationorm,lambda}`):

```bash
python scripts/train_flux.py --config config/flux.py:pickscore_lambda
```

## 7. Evaluation protocol

### 7.1 Campaign protocol

1. **Learning rate** (`screen_lr.py`): train 20-update runs at three learning rates and
   score checkpoint 20 on the tuning subset. Default grids are {1e-4, 3e-4, 6e-4} for
   PickScore with FLUX or with a non-λ method, and {5e-5, 1e-4, 2e-4} otherwise.
2. **Checkpoint** (`evaluate.py`): score every checkpoint on the tuning subset, then
   confirm the best one on the full validation split.
3. **Test** (`evaluate.py`): evaluate the selected checkpoint once on the test split.

The tuning subset is 64 prompts: the first 64 PickScore validation prompts, or
`dataset/splits/*_tuning_indices.txt`. The validation split is 256 prompts for PickScore
and OCR; for GenEval, the 64-prompt tuning subset is the whole validation split. The test
split is 1,024 PickScore prompts, 762 OCR prompts, or 2,148 GenEval prompts.

Every evaluation samples 28 steps at guidance 4.5 (DiffusionNFT: the selected guidance),
512 × 512 px, in bf16. Each image's seed is a fixed offset plus the prompt's index in the
dataset, so every method sees the same initial noise for each prompt.

The summaries report paired prompt-level bootstrap intervals (10,000 resamples, seed
20260901). The multi-seed summary adds per-seed and seed-averaged contrasts, the 2 × 2
factorial of ratio construction × damping, and training diagnostics. The diagnostics
are the late-step λ relative to τ, the clip fraction, skipped epochs and stalls.

### 7.2 Evaluating a single run directly

The evaluators score any run directory that contains `checkpoints/`. For example:

```bash
python scripts/evaluate_ocr_checkpoints.py --run-dir logs/sd35_ocr_lambda --out-dir logs/eval/ocr_lambda_validation \
    --prompt-indices-file dataset/splits/ocr_validation_indices.txt --checkpoints all
python scripts/evaluate_pickscore_checkpoints.py --run-dir logs/sd35_pickscore_lambda --method lambda \
    --out-dir logs/eval/pickscore_lambda_validation \
    --prompts-file dataset/pickscore_sfw_trainval_seed20260519/validation.txt --num-prompts 256 --checkpoints all
python scripts/evaluate_geneval_checkpoints.py --run-dir logs/sd35_geneval_lambda --method lambda \
    --out-dir logs/eval/geneval_lambda_validation \
    --prompt-indices-file dataset/splits/geneval_validation_indices.txt --checkpoints all
```

Use `--pipeline flux` for FLUX runs and `--torch-dtype fp16|bf16` to match training.
Each evaluator writes the following to `--out-dir`:

- `selection.json`: the best checkpoint;
- `checkpoint_summary.csv`: per-checkpoint means;
- `checkpoint-*_per_image.jsonl`: per-image scores;
- `images/`: the generated images, which are the source of the qualitative comparisons.

## 8. Analysis and figures

| Figure or table | Command |
|---|---|
| Law-audit diagnostics (one run) | `python scripts/plots/plot_phase0_metrics.py logs/tiny/tiny_sd3_audit_baseline-seed42/<run>/metrics.jsonl --output-dir figures` |
| Baseline vs λ-z clipping | `python scripts/plots/compare_phase0_runs.py --run baseline=<baseline metrics.jsonl> --run zclip=<zclip metrics.jsonl> --output-dir figures --output-prefix phase0_comparison`, then `python scripts/plots/plot_baseline_vs_zclip.py figures/phase0_comparison_summary.csv --output figures/phase0_baseline_vs_zclip.png` |
| Windowed late-step λ / τ (three-seed campaign) | `python scripts/plots/plot_windowed_lambda.py --out figures/sd35_windowed_lambda` |
| Single-seed tables | `python scripts/analysis/summarize_single_seed.py` → `$CAMPAIGN_DIR/eval/summary_single_seed/` |
| Multi-seed, ablation, budget-enforcement and DiffusionNFT tables | `python scripts/analysis/summarize_multi_seed.py` → `$CAMPAIGN_DIR/eval/summary_multi_seed/` |

## 9. Repository layout

```text
config/                 experiment configurations (section 5)
flow_grpo/
  phase0_diagnostics.py path-variance (λ) estimators and diagnostics
  rewards.py            PickScore, OCR, GenEval and JPEG-compressibility rewards
  ocr.py, ocr_worker.py OCR reward with the CPU worker process
  diffusers_patch/      SD3 and FLUX samplers with log-probabilities
scripts/
  train_sd3.py          GRPO trainer for SD3 / SD3.5 (all ratio constructions and λ controls)
  train_flux.py         GRPO trainer for FLUX.1-dev
  evaluate_*.py         checkpoint evaluators (PickScore, OCR, GenEval)
  prepare_data.py       prompt sets and splits
  campaign/             multi-GPU training, learning-rate screens, checkpoint selection
  analysis/             result tables and paired bootstrap
  plots/                figures
  diffusionnft/         DiffusionNFT checkout patch
```

## 10. License

MIT (see `LICENSE`). The code builds on [Flow-GRPO](https://github.com/yifan123/flow_grpo)
(MIT). The GenEval reward server and DiffusionNFT are separate projects with their own
licenses.
