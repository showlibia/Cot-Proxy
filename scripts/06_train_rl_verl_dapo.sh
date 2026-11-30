#!/usr/bin/env bash
# Stage 2 full-parameter AppWorld RL. Run from the checkout on a Linux CUDA node.
# ALGORITHM=dapo VERL_ROOT=/path/to/verl NPROC_PER_NODE=8 bash scripts/06_train_rl_verl_dapo.sh
# ALGORITHM=grpo bash scripts/06_train_rl_verl_dapo.sh trainer.total_training_steps=2
# CONFIG_PATH, MODEL_PATH, TRAIN_PARQUET and VAL_PARQUET override the defaults.
# Additional arguments are passed to Hydra.
set -euo pipefail

export PYTHONPATH="$PWD/src${VERL_ROOT:+:$VERL_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

launch_config="$(
    python3 - "${CONFIG_PATH:-configs/rl_appworld_dapo.yaml}" <<'PY'
import json
import os
import sys
from pathlib import Path

from cot_proxy.schemas import load_yaml_config

config = load_yaml_config(sys.argv[1])
algorithm = os.getenv("ALGORITHM") or config["algorithm"]
if algorithm not in ("dapo", "grpo", "rloo"):
    raise SystemExit("ALGORITHM must be dapo, grpo, or rloo.")

agent_config = Path(config["agent_loop_config_path"]).resolve()
agent_name = config["agent_loop_name"]
agent = next(item for item in load_yaml_config(agent_config) if item["name"] == agent_name)
response_length = agent["max_total_tokens"]
prompt_length = int(os.getenv("MAX_PROMPT_LENGTH", "2048"))
train_batch = int(os.getenv("TRAIN_BATCH_SIZE", "8"))
rollout = config["rollout"]
clip_low = config["clip_ratio_low"]
clip_high = config["clip_ratio_high"] if algorithm == "dapo" else clip_low
actor_prefix = "actor_rollout_ref.actor"
rollout_prefix = "actor_rollout_ref.rollout"
overrides = {
    "algorithm.adv_estimator": "rloo" if algorithm == "rloo" else "grpo",
    "algorithm.use_kl_in_reward": False,
    "critic.enable": False,
    "data.train_files": os.getenv("TRAIN_PARQUET", f"data/rl/appworld_{config['train_split']}.parquet"),
    "data.val_files": os.getenv("VAL_PARQUET", "data/rl/appworld_dev.parquet"),
    "data.max_prompt_length": prompt_length,
    "data.max_response_length": response_length,
    "data.return_raw_chat": True,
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
    f"{actor_prefix}.use_kl_loss": True,
    f"{actor_prefix}.kl_loss_coef": config["kl_loss_coef"],
    f"{actor_prefix}.loss_agg_mode": config["loss_agg_mode"],
    f"{actor_prefix}.ppo_mini_batch_size": train_batch,
    f"{actor_prefix}.use_dynamic_bsz": True,
    f"{actor_prefix}.ppo_max_token_len_per_gpu": prompt_length + response_length,
    f"{rollout_prefix}.name": rollout["name"],
    f"{rollout_prefix}.mode": rollout["mode"],
    f"{rollout_prefix}.n": config["n_rollouts_per_task"],
    f"{rollout_prefix}.temperature": rollout["temperature"],
    f"{rollout_prefix}.top_p": rollout["top_p"],
    f"{rollout_prefix}.gpu_memory_utilization": rollout["gpu_memory_utilization"],
    f"{rollout_prefix}.tensor_model_parallel_size": int(os.getenv("ROLLOUT_TP_SIZE", "1")),
    f"{rollout_prefix}.max_model_len": response_length,
    f"{rollout_prefix}.multi_turn.enable": True,
    f"{rollout_prefix}.agent.default_agent_loop": agent_name,
    f"{rollout_prefix}.agent.agent_loop_config_path": str(agent_config),
    "custom_reward_function.path": str(Path("src/cot_proxy/rl/reward.py").resolve()),
    "custom_reward_function.name": "compute_score",
    "trainer.n_gpus_per_node": int(os.getenv("NPROC_PER_NODE", "8")),
    "trainer.use_legacy_worker_impl": "enable",
    "trainer.logger": ["console"],
    "trainer.project_name": "cot-proxy-appworld",
    "trainer.experiment_name": algorithm,
    "trainer.default_local_dir": str(Path(config["checkpoint_root"]) / algorithm),
    "trainer.save_freq": 10,
    "trainer.test_freq": 10,
}
if algorithm == "dapo":
    overrides.update(
        {
            "hydra.searchpath": ["pkg://verl.trainer.config"],
            "data.gen_batch_size": int(os.getenv("GEN_BATCH_SIZE", str(train_batch))),
            "algorithm.filter_groups.enable": config["filter_groups_all_same"],
            "algorithm.filter_groups.metric": "seq_reward",
            "algorithm.filter_groups.max_num_gen_batches": int(os.getenv("MAX_GEN_BATCHES", "10")),
        }
    )

print(algorithm)
for key, value in overrides.items():
    print(f"{key}={json.dumps(value)}")
PY
)"
mapfile -t launch < <(printf '%s\n' "$launch_config")

if [[ "${launch[0]}" != dapo ]]; then
    exec python3 -m verl.trainer.main_ppo "${launch[@]:1}" "$@"
fi

# The v0.7.0 DAPO recipe implements group filtering. In a private copy, retain
# the AgentLoop mask so injected observations stay outside the policy loss.
exec python3 - "${launch[@]:1}" "$@" <<'PY'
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
    trainer.write_text(
        source.replace(assignment, guarded),
        encoding="utf-8",
    )
    # Child Ray processes inherit the overlay import path.
    pythonpath = os.pathsep.join([directory, os.environ["PYTHONPATH"]])
    env = {**os.environ, "PYTHONPATH": pythonpath}
    command = [sys.executable, "-m", "recipe.dapo.main_dapo", *sys.argv[1:]]
    raise SystemExit(subprocess.call(command, env=env))
PY
