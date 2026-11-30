# CoT-Proxy execution plan

Stage 1 adapts the paper's cross-format distillation recipe to AppWorld and verl. Stage 2 extends the resulting policy with online reinforcement learning in AppWorld. [CoT-Proxy, arXiv:2611.33148](https://arxiv.org/abs/2611.33148)

The scaffold provides the configuration, data records, and environment interface. The collection, replay generation, verl trainers, and evaluation runners are planned integrations. Install the CPU test dependencies with `python -m pip install -e '.[dev]'`. For real rollouts, install the `appworld` extra, set `APPWORLD_ROOT` to the AppWorld workspace with benchmark data, and populate the relay settings in `.env` using `.env.example`. [AppWorld SDK](https://github.com/StonyBrookNLP/appworld)

## Stage 1 · Responses API collection and verl LoRA SFT

1. Collect three rollouts for each of the 90 AppWorld training tasks, using the LOOP-style one-shot prompt and a 50-turn limit. Evaluate each rollout and journal attempts by task ID and rollout index so collection can resume. `filter_tgc_only` selects successful trajectories for the training export. Each live local AppWorld needs its own process because the SDK shares environment state within a process.
2. Use a closed-source teacher through a Responses API relay with reasoning summaries and `store=false`. When encrypted reasoning carry is enabled, request `reasoning.encrypted_content` and pass the returned reasoning items back across turns as opaque context. Keep the API reasoning summary separate from the visible response. Extract a single Python action and strip all visible chatter surrounding it before training or execution. [CoT-Proxy, Table 7](https://arxiv.org/html/2611.33148v1)
3. Fine-tune `Qwen/Qwen3-4B-Thinking-2507` with extended verl LoRA SFT. For each assistant turn, prefill the empty `<think>\n\n</think>\n` block and mask its labels with `-100`. Supervise `<summary>...</summary>` followed by the clean Python code block. When the teacher provides no summary, supervise the action alone and record the missing summary. The action-only baseline uses the same trajectories and masks with code as the sole target. Truncate long trajectories at complete turn boundaries and align the retained turns across both formats.
4. Generate a fixed OOD replay set from the initial student on OpenR1-Math and OpenAssistant prompts. Each optimizer update mixes 17 teacher trajectories and three replay samples. Compute token-normalized cross-entropy on teacher targets. Compute forward KL from the initial student to the adapted student on replay response tokens, using a no-gradient reference forward inside `model.disable_adapter()` and computing full-vocabulary KL in chunks of 512 token positions. Reserve 100 separate samples for drift evaluation.
5. Train for eight epochs with LoRA rank 32, alpha 64, a 65,536-token cap, FSDP, and a learning rate of `1e-4`. Save adapters by `format_mode` under the SFT checkpoint root. Merge the CoT-Proxy adapter into the base model at `checkpoints/sft/cot_proxy/merged` for Stage 2.

## Stage 2 · verl multi-turn AgentLoop RL

1. Initialize full-parameter training from the merged checkpoint. Use `AppWorldAgentLoop` via the verl registry entry in `configs/agent_loop_appworld.yaml`. Enable thinking in the chat template. Sample eight rollouts per task with up to 50 turns, 4,096 generated tokens per turn, and 32,768 total tokens per rollout.
2. Preserve generated assistant token IDs for policy optimization. Parse a separate decoded view to execute clean Python and append the encoded environment observation to the active token history. Mask observation tokens from the policy loss. Stop on task completion or a rollout budget and evaluate the terminal state. Assign binary TGC as the terminal reward.
3. Use the DAPO recipe with GRPO-style group advantages, asymmetric clipping at `0.2` and `0.28`, filtering for groups with identical rewards, token-mean loss aggregation, and KL coefficient `0.001`. The project configuration can also select GRPO or RLOO.

## Evaluation

- Run the starting model, Stage 1 checkpoints for both formats, and Stage 2 checkpoints on the same AppWorld split with thinking enabled. Report TGC, SGC, average turns, average thinking length in tokens and characters, and the fraction of tasks with an emitted summary tag outside action code blocks. TGC comes from the SDK's per-task success flag. Compute SGC across the split by requiring every task in a scenario to succeed. The single-task adapter exposes the singleton SGC score and the scenario ID for grouping.
- Measure the mean forward KL from the initial model to each checkpoint over response tokens in the fixed 100-sample OOD holdout. Report the drift in `nats × 10³`.
- Run matched single-turn benchmarks through EvalScope or lm-eval hooks, keeping the prompt format and generation settings fixed across checkpoints.
