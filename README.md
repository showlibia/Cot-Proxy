# CoT-Proxy for AppWorld

CoT-Proxy transfers a closed teacher’s visible reasoning summaries and actions to a thinking model for long-horizon tasks. This implementation pairs cross-format distillation with online reinforcement learning in AppWorld. The first stage teaches the policy how to act while replay anchors its existing single-turn behavior. The second stage improves task completion using feedback from the live environment.

**Paper** · [CoT-Proxy: Cross-Format Transfer for Distilling Long-Horizon Policies, arXiv:2611.33148](https://arxiv.org/abs/2611.33148)

```mermaid
flowchart LR
    A[AppWorld train tasks] --> B[Responses API teacher]
    B --> C[Scored summaries and Python actions]
    D[Initial Qwen3-4B policy] --> E[Fixed OOD replay]
    E --> F[Stage 1: LoRA SFT]
    C --> F
    F --> G[Merged Hugging Face checkpoint]
    G --> H[Stage 2: AppWorld AgentLoop RL]
    A --> H
    H --> I[RL checkpoint]
    D --> J[Matched evaluation]
    G --> J
    I --> J
    E --> K[OOD holdout] --> J
```

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/cot_proxy/env/`, `teacher/` | AppWorld adapters, action parsing, teacher relay, and collection |
| `src/cot_proxy/data/` | Replay generation, token formatting and audits, RL task Parquet |
| `src/cot_proxy/sft/`, `rl/` | Mixed replay LoRA SFT, merge, multi-turn AgentLoop, terminal reward |
| `src/cot_proxy/eval/` | AppWorld metrics, OOD forward KL, single-turn benchmark hooks |
| `configs/`, `scripts/` | Experiment settings and launchers |
| `tests/`, `docs/` | CPU tests and the [execution plan](docs/EXECUTION_PLAN.md) |

## Installation

Use Python 3.11 or later and run the examples from the repository root.

**CPU development and tests**

```bash
python -m pip install -e '.[dev]' torch transformers
python -m pytest -v
```

**Linux CUDA cluster**

Use a CUDA-compatible PyTorch and vLLM environment for veRL 0.7.0. Install the AppWorld SDK and its benchmark data, and keep the veRL source checkout available for the DAPO recipe. [veRL v0.7.0](https://github.com/verl-project/verl/tree/v0.7.0) · [AppWorld installation](https://github.com/StonyBrookNLP/appworld#installation)

```bash
git clone --branch v0.7.0 --depth 1 https://github.com/verl-project/verl.git ../verl
export VERL_ROOT="$(cd ../verl && pwd)"
python -m pip install 'verl[vllm]==0.7.0'
python -m pip install -e '.[appworld,teacher]' transformers peft accelerate datasets
```

Install `evalscope` and `lm_eval` in the environment where you run the optional single-turn benchmarks.

## Runbook

### 0. Configure AppWorld and measure the baseline

Copy `.env.example` to `.env`. Set `APPWORLD_ROOT` to the workspace with installed AppWorld data and fill in the `TEACHER_*` relay settings. Export the environment before launching cluster workers.

```bash
cp .env.example .env
# Set APPWORLD_ROOT, TEACHER_BASE_URL, TEACHER_API_KEY, and TEACHER_MODEL in .env.
set -a
source .env
set +a
appworld install
appworld download data
BASE=Qwen/Qwen3-4B-Thinking-2507
vllm serve "$BASE" --served-model-name cot-proxy-eval --max-model-len 65536
```

From another shell, evaluate the base model on `dev` for model selection and on `test_normal` for the final comparison. Use the same vLLM context and evaluation settings for each checkpoint.

```bash
BASE=Qwen/Qwen3-4B-Thinking-2507
for split in dev test_normal; do
  python scripts/07_eval_checkpoint.py --checkpoint "$BASE" --model cot-proxy-eval \
    --split "$split" --return-token-ids --output-dir "outputs/eval/base/$split"
done
```

### 1. Collect teacher trajectories

First exercise collection offline. This also produces raw input for the offline formatting check in Step 2.

```bash
SMOKE=$(mktemp -d)
python scripts/01_collect_teacher.py --use-mock --limit-tasks 2 \
  --rollouts-per-task 1 --output "$SMOKE/teacher.jsonl"
```

Start or resume the live collection once the relay and SDK are ready.

```bash
python scripts/01_collect_teacher.py --config configs/collect_appworld.yaml
```

The live config requests three rollouts per train task, with up to 50 turns. The attempt journal lets the same command resume. The export keeps TGC successes by default. Inspect the JSON counts for failed attempts, filtered trajectories, stripped chatter, and missing-summary turns. Use a separate `--output` for pilot collections or different teacher settings. Real local AppWorld runs one world at a time per process.

### 2. Build replay, format both SFT variants, and audit

```bash
python scripts/02_build_ood_replay.py --use-mock --train-samples 4 --holdout-samples 2 \
  --train-output "$SMOKE/replay.jsonl" --holdout-output "$SMOKE/holdout.jsonl"
python scripts/03_prepare_datasets.py --use-mock-tokenizer --use-mock-env \
  --raw-teacher-jsonl "$SMOKE/teacher.jsonl" --raw-replay-jsonl "$SMOKE/replay.jsonl" \
  --output-teacher-jsonl "$SMOKE/formatted_teacher.jsonl" \
  --output-replay-jsonl "$SMOKE/formatted_replay.jsonl" \
  --rl-output-parquet "$SMOKE/train.parquet" --audit-report "$SMOKE/audit.json"
python scripts/07_eval_checkpoint.py --checkpoint mock-student --use-mock \
  --limit-tasks 2 --output-dir "$SMOKE/eval"
```

For a live run, replay uses the initial student on OpenR1-Math and OpenAssistant prompts. It writes 1,000 train samples and reserves 100 disjoint holdout samples.

```bash
python scripts/02_build_ood_replay.py --config configs/ood_replay.yaml
python scripts/03_prepare_datasets.py --sft-config configs/sft_cot_proxy.yaml
python scripts/03_prepare_datasets.py --sft-config configs/sft_action_only.yaml --rl-split dev
```

Raw JSONL lives under `data/teacher/` and `data/replay/`. Each SFT YAML points its trainer at `teacher.jsonl` and `replay.jsonl` under `data/formatted/<format_mode>/`. The commands also write `data/rl/appworld_train.parquet` and `data/rl/appworld_dev.parquet`. Before training, inspect each mode's `audit.json` for nonempty teacher and replay exports, `empty_think_mask_rate` of `1.0`, and the counts of supervised tokens, missing summaries, chatter, truncated turns, and dropped rows.

### 3. Train and merge the Stage 1 adapters

Each optimizer step mixes 17 teacher trajectories and three replay responses. The policy receives token-normalized cross-entropy on teacher targets and chunked forward KL on replay responses. The default schedule uses eight epochs, LoRA rank 32 and alpha 64, and a 65,536-token cap.

```bash
BASE=Qwen/Qwen3-4B-Thinking-2507
for mode in cot_proxy action_only; do
  NPROC_PER_NODE=8 CONFIG_PATH="configs/sft_$mode.yaml" bash scripts/04_train_sft_verl.sh
  python scripts/05_merge_lora.py --base-model "$BASE" \
    --adapter-path "checkpoints/sft/$mode/adapter" \
    --output-dir "checkpoints/sft/$mode/merged"
done
```

`NPROC_PER_NODE` selects the number of 80 GB GPUs available on the node. Serve each merged checkpoint and evaluate on `dev` as in Step 0. Advance the CoT-Proxy checkpoint when it loads as a standalone model, matches or improves base and action-only TGC and SGC on `dev`, and meets the drift, summary leakage, and capability tolerances set for the experiment. Keep `test_normal` out of checkpoint selection.

### 4. Train Stage 2 with multi-turn AppWorld RL

Stop the standalone evaluation server before reusing its GPUs. Stage 2 starts from `checkpoints/sft/cot_proxy/merged`. For concurrent rollouts, run the following in a separate terminal on the rollout node. Set `APPWORLD_ROOT` to the installed benchmark data root. The helper runs one `appworld serve environment` process per port, waits for HTTP readiness, and prints an export to copy into the training shell. Ctrl-C stops the pool. AppWorld's CLI binds all interfaces, so use ports on a private node.

```bash
APPWORLD_ROOT=/path/to/appworld APPWORLD_VENV=/path/to/appworld-venv \
  BASE_PORT=9000 bash scripts/06a_start_appworld_pool.sh 8
```

Use `APPWORLD_BIN` to specify the executable directly. The trainer accepts `remote_environment_urls` in `configs/agent_loop_appworld.yaml`, then `APPWORLD_ENV_URLS`, then `APPWORLD_ENV_URL`, in that order. Dedicate the endpoints to one training job. One asynchronous Ray rollout worker leases one sandbox per trajectory, so samples of the same task can run concurrently on different ports. With no URLs, each worker serializes its local AppWorld SDK calls.

| `ALGORITHM` | Advantage and rollouts per task | Clip low / high | Loss aggregation | Actor KL |
|---|---|---|---|---|
| `dapo` | Normalized GRPO, 8, resample identical-TGC groups | 0.2 / 0.28 | Token mean | 0.001 |
| `canopy` | Normalized GRPO, 32 | 0.2 / 0.2 | Token mean | 0.0001 |
| `grpo` | Normalized GRPO, 16, resample identical-TGC groups | 0.2 / 0.2 | Token mean | 0.001 |
| `rloo` | Leave-one-out baseline, 6 | 1 − 1/1.1 / 0.1 | Mean of per-trajectory token means | 0 |

All four use binary terminal TGC, zero entropy bonus, and one PPO epoch with a full training minibatch by default. Nonzero KL uses `low_var_kl`. Pass `N_ROLLOUTS` or `FILTER_GROUPS=true|false` to override group size or mixed-group resampling from the shell. Before Stage 2 RL, screen all training candidate tasks (`sft,rl_unseen`, keeping `val` held out) with `k=8` rollouts and drop `100%`-solved tasks so `n=16` rollouts focus on unsaturated tasks:

```bash
# Screen all 132 training candidate tasks (k=8), drop 100%-solved tasks.
python scripts/05b_mine_rl_hard_tasks.py \
  --checkpoint checkpoints/sft/cot_proxy/merged \
  --base-url http://127.0.0.1:8000/v1 \
  --probe-splits sft,rl_unseen \
  --rollouts-per-task 8 \
  --rl-output-parquet data/rl/appworld_stage2_rl_k8_filtered.parquet

# Train Stage 2 GRPO (n=16, filter_groups_all_same=true) on the filtered Parquet.
# Saves veRL rollout_data_dir / validation_data_dir and keeps the latest 2 FSDP checkpoints.
ALGORITHM=grpo GEN_BATCH_SIZE=12 \
  TRAIN_PARQUET=data/rl/appworld_stage2_rl_k8_filtered.parquet \
  NPROC_PER_NODE=8 bash scripts/06_train_rl_verl_dapo.sh

# Analyze saved rollouts / bad cases (metrics, loop detection, 0->1 / 1->0 checkpoint diff,
# triage JSONL, and hypothesis-driven / open-ended agent audit prompts).
# See docs/TRAJECTORY_AUDIT_PLAYBOOK.md for the human-in-the-loop audit workflow.
python scripts/08_analyze_bad_cases.py \
  outputs/appworld/eval_rl/rollouts.jsonl.gz \
  --baseline outputs/appworld/eval_sft/rollouts.jsonl.gz \
  --output-report outputs/appworld/eval_rl/bad_case_report.json \
  --export-triage-jsonl outputs/appworld/eval_rl/triage_rollouts.jsonl \
  --export-zero-pass-tasks outputs/appworld/eval_rl/zero_pass_tasks.txt
```

The RLOO port adopts Cot-Proxy's single-update schedule and binary reward. LOOP's defaults are two epochs, a fractional test-pass reward, and an absolute-advantage filter of 0.01 with worker-count rounding. Here, uniform RLOO groups contribute zero policy advantage. Setting `filter_groups_all_same: true` in a recipe enables veRL's mixed-group resampling (which routes through the mask-preserving DAPO trainer overlay). For Dr.GRPO-style training, set `norm_adv_by_std_in_grpo: false` and `loss_agg_mode: seq-mean-token-sum-norm` in the GRPO recipe. [CANOPY AppWorld launcher](https://github.com/AlibabaResearch/SignalCoverageRL/blob/efaa55b4d98b7457ff1a3dc4d2195073fda78c67/run_scripts/appworld/train/appworld_grpo_qwen3_14b_8nodes_0118.sh) · [LOOP training defaults](https://github.com/apple-aiml-research/ml-loop/blob/f14107a976e5793990329d3193df4742076c5a1d/phi_agents/rl/conf/rl/params/default.yaml)

```bash
# Short live smoke run. Use a separate checkpoint directory.
ALGORITHM=dapo NPROC_PER_NODE=8 bash scripts/06_train_rl_verl_dapo.sh \
  trainer.total_training_steps=2 trainer.save_freq=1 \
  trainer.default_local_dir=checkpoints/rl/smoke-dapo
ALGORITHM=dapo NPROC_PER_NODE=8 bash scripts/06_train_rl_verl_dapo.sh
```

Use a veRL v0.7.0 checkout and set `VERL_ROOT` to its root for DAPO. CANOPY, GRPO, and RLOO default to `main_ppo`. DAPO's private trainer copy preserves the AgentLoop mask. Pass `--print-overrides` to inspect the effective launch settings. The engine context is prompt plus response length. `max_total_tokens` independently caps each trajectory, and `max_observation_tokens` caps each observation at 3,000 tokens including its truncation marker. Sampled tokens, including model-emitted stops and malformed turns, receive loss. Injected observations, headers, thinking prefills, delimiters, and padding receive zero loss. Turn and context limits retain the sampled prefix for training. [veRL DAPO recipe](https://github.com/verl-project/verl/tree/v0.7.0/recipe/dapo)

Before scaling, confirm the live smoke run yields both TGC outcomes, preserves observation masks, applies an optimizer update with finite loss and KL, and saves a resumable checkpoint. Select the final checkpoint on `dev` using TGC, SGC, and the same capability checks as Stage 1.

Export the selected FSDP actor checkpoint before serving it for Step 5.

```bash
STEP=10  # Replace with the global step selected on dev.
python -m verl.model_merger merge --backend fsdp \
  --local_dir "checkpoints/rl/dapo/global_step_$STEP/actor" \
  --target_dir checkpoints/rl/dapo/merged
```

### 5. Evaluate AppWorld, replay drift, and single-turn capability

Serve each checkpoint with `vllm serve <checkpoint> --served-model-name cot-proxy-eval --max-model-len 65536`. Use the same held-out tasks, decoding settings, and replay file for the initial, Stage 1, and Stage 2 models.

```bash
BASE=Qwen/Qwen3-4B-Thinking-2507
CKPT=checkpoints/rl/dapo/merged
python scripts/07_eval_checkpoint.py --checkpoint "$CKPT" --model cot-proxy-eval \
  --split test_normal --base-url http://localhost:8000/v1 --return-token-ids \
  --init-model "$BASE" --holdout-replay-jsonl data/replay/holdout.jsonl \
  --kl-chunk-size 512 --emit-single-turn-cmds --output-dir outputs/eval/dapo/test_normal
```

- `summary.json` and `per_task.jsonl` report task goal completion (TGC), scenario goal completion (SGC), turns, thinking length, and summary leakage. A scenario succeeds when all its tasks in the evaluated split succeed. Use a full split to report SGC.
- `ood_kl_drift_nats_x1e3` reports initial-to-tuned forward KL over held-out response tokens in millinats per token. KL loads the two Hugging Face checkpoints locally, so leave accelerator memory available alongside the serving process.
- `single_turn_commands.json` provides argument arrays for EvalScope and lm-eval on AIME 2025, IFEval, and MMLU-Pro. Run the exported commands with matched settings. Set `--base-url` to emit endpoint-backed commands or omit it for local model commands.

### Inspect AppWorld rollouts in Harbor

```bash
python scripts/08_analyze_bad_cases.py outputs/appworld/eval_rl/rollouts.jsonl.gz \
  --export-harbor-dir outputs/harbor-jobs --harbor-job-name eval-rl
harbor view outputs/harbor-jobs
```

Open `eval-rl` and select a trial to inspect reasoning, Python actions, observations, and verifier feedback. The same command accepts `05b` probe files, `ROLLOUT_LOG_PATH` JSONL, and offline teacher files such as `datasets/offline/appworld_dev.jsonl.gz`. Add `--harbor-triage-only` for the audit shortlist, or add `--export-harbor-dir outputs/harbor-jobs` to `07_eval_checkpoint.py` during evaluation. Each export creates a new job. The export runs with Cot-Proxy’s dependencies. Run `harbor view` in the environment where Harbor is installed.

### Experiment monitoring (SwanLab & local logs)

Both training stages default to SwanLab monitoring under `project_name: cot-proxy-appworld`:

- **Stage 1 SFT (`configs/sft_*.yaml`)**: Logs rank-0 step metrics (`train/loss`, `train/teacher_ce`, `train/replay_kl`, `train/grad_norm`, `train/lr`, `train/epoch`, `train/step_time_s`, `train/step_skipped`) to `<checkpoint_dir>/metrics.jsonl` and SwanLab (`logger: [console, jsonl, swanlab]`). If `swanlab` is not installed, SFT warns and continues with the remaining backends unless `SWANLAB_REQUIRED=1`. Override via `SFT_LOGGER`, `PROJECT_NAME` / `SWANLAB_PROJ_NAME`, `EXPERIMENT_NAME`, and `SWANLAB_MODE`.
- **Stage 2 RL (`configs/rl_appworld_dapo.yaml`)**: Emits `trainer.logger=["console", "swanlab"]` (experiment name defaults to `ALGORITHM`). Override backends with `RL_LOGGER` (comma-separated subset of `console,swanlab,wandb,tensorboard,mlflow,file`) and run identity with `PROJECT_NAME` / `SWANLAB_PROJ_NAME` and `EXPERIMENT_NAME`. `SWANLAB_API_KEY`, `SWANLAB_MODE`, `SWANLAB_LOG_DIR`, `SWANLAB_PROJ_NAME`, `WANDB_API_KEY`, and `WANDB_MODE` are forwarded into Ray `runtime_env.env_vars` when set.

```bash
python -m pip install swanlab
# SWANLAB_MODE supports: cloud | local | offline | disabled
SWANLAB_MODE=local EXPERIMENT_NAME=grpo-run1 \
  ALGORITHM=grpo NPROC_PER_NODE=8 bash scripts/06_train_rl_verl_dapo.sh

# Switch or disable Stage 2 remote trackers (e.g. console-only or TensorBoard)
RL_LOGGER=console,tensorboard ALGORITHM=grpo bash scripts/06_train_rl_verl_dapo.sh
```

## Engineering guardrails

- Execute only the extracted Python action in AppWorld. Strip visible chatter and keep the teacher’s API reasoning summary in its own field.
- Mask every token of the empty `<think>\n\n</think>\n` prefill with `-100`. Keep complete turns, and use the CoT-Proxy retained-turn count for the action-only control.
- Compute reference logits without gradients inside `disable_adapter()`. Compute full-vocabulary forward KL in token chunks to limit peak memory.
- `AppWorldAgentLoop` feeds sampled tokens back unchanged. It decodes a separate view for action parsing, appends encoded observations as context, and masks those observations from the policy loss.
- Every rollout opens its own AppWorld sandbox and closes it after scoring. Local SDK worlds are serialized per process to protect shared simulator state.
