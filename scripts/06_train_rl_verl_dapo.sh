#!/usr/bin/env bash
# Stage 2 full-parameter AppWorld RL. Run from the checkout on a Linux CUDA node.
# ALGORITHM=dapo VERL_ROOT=/path/to/verl NPROC_PER_NODE=8 bash scripts/06_train_rl_verl_dapo.sh
# ALGORITHM=grpo bash scripts/06_train_rl_verl_dapo.sh trainer.total_training_steps=2
# CONFIG_PATH, MODEL_PATH, TRAIN_PARQUET, VAL_PARQUET, CHECKPOINT_ROOT, MAX_PROMPT_LENGTH, RL_LOGGER, PROJECT_NAME and EXPERIMENT_NAME override defaults.
# Additional arguments are passed to Hydra.
set -euo pipefail

export PYTHONPATH="$PWD/src${VERL_ROOT:+:$VERL_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-python3}"

launch_config="$(
    "$python_bin" - "${CONFIG_PATH:-configs/rl_appworld_dapo.yaml}" <<'PY'
import json
import os
import sys
from pathlib import Path

import yaml

sys.stdout.reconfigure(newline="\n")
config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
algorithm = os.getenv("ALGORITHM") or config["algorithm"]
if algorithm not in ("dapo", "canopy", "grpo", "rloo"):
    raise SystemExit("ALGORITHM must be dapo, canopy, grpo, or rloo.")
recipe = config.get("recipes", {}).get(algorithm, {})
rollout = {**config["rollout"], **recipe.get("rollout", {})}
config.update(recipe)

agent_config = Path(config["agent_loop_config_path"]).resolve()
agent_name = config["agent_loop_name"]
agents = yaml.safe_load(agent_config.read_text(encoding="utf-8"))
agent = next(item for item in agents if item["name"] == agent_name)
response_length = config.get("max_response_length", agent["max_total_tokens"])
raw_prompt_length = os.getenv("MAX_PROMPT_LENGTH")
prompt_length = (
    int(raw_prompt_length)
    if raw_prompt_length is not None and raw_prompt_length.strip()
    else int(config.get("max_prompt_length", 6144))
)
if prompt_length < 1:
    raise SystemExit("MAX_PROMPT_LENGTH must be positive.")
train_batch = int(os.getenv("TRAIN_BATCH_SIZE", "8"))
if os.getenv("N_ROLLOUTS"):
    config["n_rollouts_per_task"] = int(os.environ["N_ROLLOUTS"])
if os.getenv("FILTER_GROUPS"):
    raw_filter = os.environ["FILTER_GROUPS"].strip().lower()
    if raw_filter not in ("true", "false", "1", "0"):
        raise SystemExit("FILTER_GROUPS must be true, false, 1, or 0.")
    config["filter_groups_all_same"] = raw_filter in ("true", "1")
clip_low = config["clip_ratio_low"]
clip_high = config["clip_ratio_high"]
if config["n_rollouts_per_task"] < 2:
    raise SystemExit("Group advantages require at least two rollouts per task.")
supported_loggers = ("console", "swanlab", "wandb", "tensorboard", "mlflow", "file")
raw_logger = os.getenv("RL_LOGGER")
if raw_logger is not None:
    loggers = [item.strip().lower() for item in raw_logger.split(",") if item.strip()]
else:
    cfg_logger = config.get("logger", ["console", "swanlab"])
    if isinstance(cfg_logger, str):
        loggers = [item.strip().lower() for item in cfg_logger.split(",") if item.strip()]
    else:
        loggers = [str(item).strip().lower() for item in cfg_logger if str(item).strip()]
if not loggers:
    raise SystemExit(
        f"RL_LOGGER must specify at least one backend from: {', '.join(supported_loggers)}."
    )
invalid_loggers = [item for item in loggers if item not in supported_loggers]
if invalid_loggers:
    raise SystemExit(
        f"Unsupported RL_LOGGER backend(s): {', '.join(invalid_loggers)}. "
        f"Supported veRL v0.7.0 loggers: {', '.join(supported_loggers)}."
    )
loggers = list(dict.fromkeys(loggers))
project_name = (
    os.getenv("PROJECT_NAME")
    or os.getenv("SWANLAB_PROJ_NAME")
    or config.get("project_name")
    or "cot-proxy-appworld"
)
experiment_name = os.getenv("EXPERIMENT_NAME") or config.get("experiment_name") or algorithm
raw_gpu_mem_util = os.getenv("ROLLOUT_GPU_MEM_UTIL")
gpu_mem_util = (
    float(raw_gpu_mem_util)
    if raw_gpu_mem_util is not None and raw_gpu_mem_util.strip()
    else rollout["gpu_memory_utilization"]
)
if not (0.0 < gpu_mem_util <= 1.0):
    raise SystemExit("ROLLOUT_GPU_MEM_UTIL must be in (0, 1].")
raw_checkpoint_root = os.getenv("CHECKPOINT_ROOT")
checkpoint_root = (
    raw_checkpoint_root.strip()
    if raw_checkpoint_root is not None and raw_checkpoint_root.strip()
    else config["checkpoint_root"]
)
actor_prefix = "actor_rollout_ref.actor"
rollout_prefix = "actor_rollout_ref.rollout"
overrides = {
    "algorithm.adv_estimator": "rloo" if algorithm == "rloo" else "grpo",
    "algorithm.use_kl_in_reward": False,
    "algorithm.norm_adv_by_std_in_grpo": config.get("norm_adv_by_std_in_grpo", True),
    "critic.enable": False,
    "data.train_files": os.getenv("TRAIN_PARQUET", f"data/rl/appworld_{config['train_split']}.parquet"),
    "data.val_files": os.getenv("VAL_PARQUET", "data/rl/appworld_dev.parquet"),
    "data.max_prompt_length": prompt_length,
    "data.max_response_length": response_length,
    "data.return_raw_chat": True,
    "data.filter_overlong_prompts": True,
    "data.seed": config["seed"],
    "++data.apply_chat_template_kwargs.enable_thinking": config["enable_thinking"],
    "data.train_batch_size": train_batch,
    "actor_rollout_ref.model.path": os.getenv("MODEL_PATH", config["model"]),
    "actor_rollout_ref.model.use_remove_padding": True,
    "actor_rollout_ref.model.enable_gradient_checkpointing": True,
    f"{actor_prefix}.strategy": "fsdp2",
    f"{actor_prefix}.optim.lr": config["learning_rate"],
    f"{actor_prefix}.clip_ratio": clip_low,
    f"{actor_prefix}.clip_ratio_low": clip_low,
    f"{actor_prefix}.clip_ratio_high": clip_high,
    f"{actor_prefix}.use_kl_loss": config["kl_loss_coef"] > 0,
    f"{actor_prefix}.kl_loss_coef": config["kl_loss_coef"],
    f"{actor_prefix}.kl_loss_type": config.get("kl_loss_type", "low_var_kl"),
    f"{actor_prefix}.entropy_coeff": config.get("entropy_coeff", 0.0),
    f"{actor_prefix}.loss_agg_mode": config["loss_agg_mode"],
    f"{actor_prefix}.ppo_mini_batch_size": config.get("ppo_mini_batch_size") or train_batch,
    f"{actor_prefix}.ppo_epochs": config.get("ppo_epochs", 1),
    f"{actor_prefix}.use_dynamic_bsz": True,
    f"{actor_prefix}.ppo_max_token_len_per_gpu": prompt_length + response_length,
    f"{actor_prefix}.entropy_from_logits_with_chunking": True,
    f"{rollout_prefix}.name": rollout["name"],
    f"{rollout_prefix}.mode": rollout["mode"],
    f"{rollout_prefix}.n": config["n_rollouts_per_task"],
    f"{rollout_prefix}.temperature": rollout["temperature"],
    f"{rollout_prefix}.top_p": rollout["top_p"],
    f"{rollout_prefix}.val_kwargs.do_sample": True,
    f"{rollout_prefix}.val_kwargs.temperature": rollout["temperature"],
    f"{rollout_prefix}.val_kwargs.top_p": rollout["top_p"],
    f"{rollout_prefix}.gpu_memory_utilization": gpu_mem_util,
    f"{rollout_prefix}.tensor_model_parallel_size": int(os.getenv("ROLLOUT_TP_SIZE", "1")),
    f"{rollout_prefix}.max_model_len": prompt_length + response_length,
    f"{rollout_prefix}.multi_turn.enable": True,
    f"{rollout_prefix}.agent.default_agent_loop": agent_name,
    f"{rollout_prefix}.agent.agent_loop_config_path": str(agent_config),
    "custom_reward_function.path": str(Path("src/cot_proxy/rl/reward.py").resolve()),
    "custom_reward_function.name": "compute_score",
    "trainer.n_gpus_per_node": int(os.getenv("NPROC_PER_NODE", "8")),
    "trainer.use_legacy_worker_impl": "enable",
    "trainer.logger": loggers,
    "trainer.project_name": project_name,
    "trainer.experiment_name": experiment_name,
    "trainer.default_local_dir": str(Path(checkpoint_root) / algorithm),
    "trainer.save_freq": int(os.getenv("SAVE_FREQ", config.get("save_freq", 10))),
    "trainer.test_freq": int(os.getenv("TEST_FREQ", config.get("test_freq", 10))),
}
if "top_k" in rollout and rollout["top_k"] is not None:
    overrides[f"{rollout_prefix}.top_k"] = int(rollout["top_k"])
    overrides[f"{rollout_prefix}.val_kwargs.top_k"] = int(rollout["top_k"])
raw_keep = os.getenv("MAX_CKPT_TO_KEEP")
keep_ckpt = (
    config.get("max_actor_ckpt_to_keep")
    if raw_keep is None
    else (None if raw_keep.strip().lower() in ("", "none", "null", "0") else int(raw_keep))
)
if keep_ckpt is not None:
    overrides["trainer.max_actor_ckpt_to_keep"] = keep_ckpt
log_root = Path(config.get("rollout_log_root", "outputs/rl")) / algorithm
raw_rollout_dir = os.getenv("ROLLOUT_DATA_DIR")
rollout_dir = (
    str(log_root / "train_rollouts")
    if raw_rollout_dir is None
    else (None if raw_rollout_dir.strip().lower() in ("", "off", "none", "null") else raw_rollout_dir)
)
if rollout_dir is not None:
    overrides["trainer.rollout_data_dir"] = rollout_dir
raw_val_dir = os.getenv("VAL_DATA_DIR")
val_dir = (
    str(log_root / "val_rollouts")
    if raw_val_dir is None
    else (None if raw_val_dir.strip().lower() in ("", "off", "none", "null") else raw_val_dir)
)
if val_dir is not None:
    overrides["trainer.validation_data_dir"] = val_dir
if rollout["name"] == "vllm":
    # v0.7.0's async server resets its local max_model_len from HF config
    # before merging engine_kwargs into the vLLM CLI arguments.
    overrides[f"++{rollout_prefix}.engine_kwargs.vllm.max_model_len"] = "${actor_rollout_ref.rollout.max_model_len}"
    if "enable_prefix_caching" in rollout:
        overrides[f"++{rollout_prefix}.engine_kwargs.vllm.enable_prefix_caching"] = bool(
            rollout["enable_prefix_caching"]
        )
    if "enable_chunked_prefill" in rollout:
        chunked_prefill = bool(rollout["enable_chunked_prefill"])
        overrides[f"{rollout_prefix}.enable_chunked_prefill"] = chunked_prefill
        overrides[f"++{rollout_prefix}.engine_kwargs.vllm.enable_chunked_prefill"] = chunked_prefill
url_env = os.getenv("APPWORLD_ENV_URLS") or os.getenv("APPWORLD_ENV_URL")
if url_env or agent.get("remote_environment_urls"):
    # One Ray actor owns the queue. Its sample coroutines still run concurrently.
    overrides[f"{rollout_prefix}.agent.num_workers"] = 1
if url_env:
    overrides["++ray_kwargs.ray_init.runtime_env.env_vars.APPWORLD_ENV_URLS"] = url_env
for env_key in (
    "ROLLOUT_LOG_PATH",
    "ROLLOUT_LOG_MODE",
    "SWANLAB_API_KEY",
    "SWANLAB_MODE",
    "SWANLAB_LOG_DIR",
    "SWANLAB_PROJ_NAME",
    "WANDB_API_KEY",
    "WANDB_MODE",
):
    if os.getenv(env_key):
        overrides[f"++ray_kwargs.ray_init.runtime_env.env_vars.{env_key}"] = os.environ[env_key]
use_dapo = algorithm == "dapo" or config.get("filter_groups_all_same", False)
if use_dapo:
    overrides.update(
        {
            "hydra.searchpath": ["pkg://verl.trainer.config"],
            "data.gen_batch_size": int(os.getenv("GEN_BATCH_SIZE", str(train_batch))),
            "algorithm.filter_groups.enable": config["filter_groups_all_same"],
            "algorithm.filter_groups.metric": "seq_reward",
            "algorithm.filter_groups.max_num_gen_batches": int(os.getenv("MAX_GEN_BATCHES", "10")),
        }
    )

print("dapo" if use_dapo else "ppo")
for key, value in overrides.items():
    print(f"{key}={json.dumps(value)}")
PY
)"
mapfile -t launch < <(printf '%s\n' "$launch_config")

if [[ "${1:-}" == --print-overrides ]]; then
    printf '%s\n' "${launch[@]:1}"
    exit 0
fi

if [[ "${launch[0]}" != dapo ]]; then
    exec "$python_bin" -m verl.trainer.main_ppo "${launch[@]:1}" "$@"
fi

# The v0.7.0 DAPO recipe implements group filtering. In a private copy, retain
# the AgentLoop mask so injected observations stay outside the policy loss.
exec "$python_bin" - "${launch[@]:1}" "$@" <<'PY'
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    spec = find_spec("recipe.dapo.main_dapo")
except ModuleNotFoundError:
    spec = None
if spec is None or spec.origin is None:
    raise SystemExit("DAPO requires the veRL v0.7.0 source checkout. Set VERL_ROOT to it.")

original = Path(spec.origin).parent
with TemporaryDirectory(prefix="cot-proxy-dapo-") as directory:
    package = Path(directory) / "recipe"
    package.mkdir()
    (package / "__init__.py").touch()
    recipe = package / "dapo"
    shutil.copytree(original, recipe, ignore=shutil.ignore_patterns("__pycache__"))
    trainer = recipe / "dapo_ray_trainer.py"
    source = trainer.read_text(encoding="utf-8")
    assignment = '\n        batch.batch["response_mask"] = compute_response_mask(batch)\n'
    if source.count(assignment) != 1:
        raise SystemExit("The DAPO recipe differs from the veRL v0.7.0 source checkout.")
    guarded = '\n        if "response_mask" not in batch.batch:\n    ' + assignment[1:]
    source = source.replace(assignment, guarded)
    # A masked infrastructure failure would turn an all-pass group into
    # apparent reward variance and shift every healthy sibling's advantage.
    # Drop the whole UID before counting prompts to keep fixed group sizes.
    count = "                        num_prompt_in_batch += len(kept_prompt_uids)"
    if source.count(count) != 1:
        raise SystemExit("Unsupported veRL DAPO group filter. Expected v0.7.0.")
    exclude_masked = """                        invalid_uids = {
                            uid for uid, tokens in zip(
                                new_batch.non_tensor_batch["uid"],
                                new_batch.non_tensor_batch["action_tokens"],
                                strict=True,
                            ) if tokens == 0
                        }
                        kept_prompt_uids = [uid for uid in kept_prompt_uids if uid not in invalid_uids]
"""
    trainer.write_text(source.replace(count, exclude_masked + count), encoding="utf-8")
    # Child Ray processes inherit the overlay import path.
    pythonpath = os.pathsep.join([directory, os.environ["PYTHONPATH"]])
    env = {**os.environ, "PYTHONPATH": pythonpath}
    command = [sys.executable, "-m", "recipe.dapo.main_dapo", *sys.argv[1:]]
    raise SystemExit(subprocess.call(command, env=env))
PY
