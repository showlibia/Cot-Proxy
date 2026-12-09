# AppWorld RL 轨迹审计操作手册（人机协作闭环）

参考 *RL Training Notes (1): A Practical Guide to Reading Trajectories* 的两层审计框架：**自动化指标负责“决定何时看、看哪几条”，人工 + Agent 阅读负责“定位根因、验证改动是否有效”**。

---

## 一、自动化已替你完成的部分

运行 [scripts/08_analyze_bad_cases.py](../scripts/08_analyze_bad_cases.py) 会一次性产出 `bad_case_report.json`、`audit_report.md` 和精选子集 `triage_rollouts.jsonl`：

1. **四维指标看板（Layer 1）**：
   - **Reward**：`rollout_pass_rate`、任务 `0% / mixed / 100%` 分布、`zero_variance_group_rate`（预警 GRPO 信号枯竭）、`inefficient_pass_count`（通过但超长或带循环的低效轨迹）。
   - **Length**：`turns` 的 `mean / p50 / p90 / max`、成功 vs 失败平均轮数对比、`response_tokens_p90`。
   - **Error**：`runtime_error`、`context_limit`、`max_turns`、`format_error`、`observation_overflow`。
   - **Thinking & Loops**：`avg_think_tokens`、`think_char_ratio`、`unclosed_think`、`summary_leakage_rate`、**`token_loop_rate`**（文本复读）与 **`tool_loop_rate`**（重复代码或无信息增益的重复 API 调用）。
2. **优先抽样队列（Layer 2 Triage）**：
   - 自动挑出 Top-K 报错/超预算轨迹、超长/带循环的失败轨迹、**低效的成功轨迹**，以及加 `--baseline` 后的 **`0 -> 1` 提分题、`1 -> 0` 退化题、成功但轮数膨胀题**。
3. **双 Prompt 审计包**：
   - `audit_report.md` 末尾自动生成 **Prompt A（假设驱动，带触发告警）** 和 **Prompt B（开放式无先验，防确认偏误）**，可直接把 `triage_rollouts.jsonl` 交给代码/审计 Agent 跑深度审查。

---

### 在 Harbor Web UI 查看轨迹

```bash
python scripts/08_analyze_bad_cases.py outputs/stage2_rl_probe/probe_rollouts.jsonl.gz \
  --export-harbor-dir outputs/harbor-jobs --harbor-job-name probe-triage \
  --harbor-triage-only --triage-top-k 5
harbor view outputs/harbor-jobs
```

打开 `probe-triage` 后按任务查看各次 rollout。省略 `--harbor-triage-only` 可导出全部输入，也可以直接传入 `ROLLOUT_LOG_PATH`、评测的 `rollouts.jsonl.gz` 或教师 `TrajectoryRecord` 文件。评测时给 `07_eval_checkpoint.py` 加 `--export-harbor-dir outputs/harbor-jobs` 即可同步导出。两条命令都会打印 `harbor_job_dir` 和 `harbor_view_command`。自定义 job 名需在该目录下唯一，省略时自动生成。

`reward` 取自 TGC，SGC 单独显示。展开轨迹可以对照每轮推理、`python_exec` 代码和环境输出，Verifier 页保留失败标签和 `eval_failures` 原文。学生的输出 token 数取 `action_tokens`，包含环境反馈的 `total_response_tokens` 保存在轨迹 `extra` 中。离线数据缺少运行时间和 Harbor 任务包，导出时间用于标记 trial 完成，锁文件用 AppWorld 任务标识生成摘要。

### 实时训练监控（SwanLab 与本地日志）

用 SwanLab 曲线负责**实时发现异常时机**，再配合 `08_analyze_bad_cases.py` 与 Harbor 定位具体轨迹根因：

- **Stage 1 SFT**：默认启用 `logger: [console, jsonl, swanlab]`（`project_name: cot-proxy-appworld`）。Rank-0 每步将 `train/loss`、`train/teacher_ce`、`train/replay_kl`、`train/grad_norm`、`train/lr`、`train/step_time_s`、`train/step_skipped` 写入 `<checkpoint_dir>/metrics.jsonl` 并同步上报 SwanLab；未安装 `swanlab` 时自动告警降级（设 `SWANLAB_REQUIRED=1` 可改为硬失败）。可用 `SFT_LOGGER`、`PROJECT_NAME` / `SWANLAB_PROJ_NAME`、`EXPERIMENT_NAME`、`SWANLAB_MODE` 覆盖。
- **Stage 2 RL**：`configs/rl_appworld_dapo.yaml` 默认配置 `trainer.logger=["console", "swanlab"]`（`project_name: cot-proxy-appworld`，`experiment_name` 默认取 `ALGORITHM`）。支持通过 `SWANLAB_MODE=cloud|local|offline|disabled` 切换在线/本地/离线/关闭模式，通过 `RL_LOGGER`（逗号分隔，支持 `console,swanlab,wandb,tensorboard,mlflow,file`）切换后端，通过 `PROJECT_NAME` / `SWANLAB_PROJ_NAME`、`EXPERIMENT_NAME` 指定实验名；`SWANLAB_*` 与 `WANDB_*` 环境变量会自动透传至 Ray `runtime_env.env_vars`。

```bash
# 例：本地 SwanLab 模式启动 Stage 2 GRPO；或用 RL_LOGGER=console 仅控制台输出
SWANLAB_MODE=local EXPERIMENT_NAME=grpo-k8 \
  ALGORITHM=grpo NPROC_PER_NODE=8 bash scripts/06_train_rl_verl_dapo.sh
```

## 二、你需要做的事情（按训练节点 Checklist）

### 节点 1：Stage 1 SFT 完成后（进 RL 之前）
1. 在 `val`（15 题）跑 `07_eval_checkpoint.py`，并对训练候选池跑 `05b_mine_rl_hard_tasks.py`（`k=8`）。
2. 跑一次审计脚本检查基线健康度：
   ```bash
   python scripts/08_analyze_bad_cases.py \
     outputs/stage2_rl_probe/probe_rollouts.jsonl.gz \
     --output-report outputs/stage2_rl_probe/bad_case_report.json \
     --export-triage-jsonl outputs/stage2_rl_probe/triage_rollouts.jsonl
   ```
3. **你要重点确认的 3 件事**：
   - `summary_leakage_rate < 2%` 且 `avg_think_tokens` 没有塌缩到 0（确认 CoT-Proxy 跨格式迁移正常）；
   - `format_error_rollout_rate` 和 `unclosed_think_rate` 处于低位（否则先调 SFT / OOD Replay 配比，不要带病进 RL）；
   - 记录 `num_dropped_saturated` 与剩余题池数量（作为 Stage 2 RL 的基线）。

### 节点 2：Stage 2 RL 训练中（每 10 step / 约 1 epoch，与 `save_freq=10`、`test_freq=10` 对齐；**上涨、平台、下降都要看**）
- **不要只在 reward 不涨时才看轨迹**；reward 上涨时也要看是不是靠“多翻 20 轮硬凑”涨上去的。
- 把最新 `val` 评测的 `rollouts.jsonl.gz` 与 SFT 基线做跨 checkpoint diff：
  ```bash
  python scripts/08_analyze_bad_cases.py \
    outputs/eval/rl_step40/rollouts.jsonl.gz \
    --baseline outputs/eval/sft/rollouts.jsonl.gz \
    --output-report outputs/eval/rl_step40/audit.json \
    --export-triage-jsonl outputs/eval/rl_step40/triage.jsonl
  ```
- **人工抽读 `audit_report.md` 里的 5–10 条重点轨迹，按 4 个阶段快速过一遍**：
  1. **API 发现 / 检索（Search）**：是否先查 `show_api_doc`、有没有反复调用同一查询接口不换参数？
  2. **规划（Planning）**：是否一开始漏掉关键约束（如日期范围、翻页 `page_index`、排除条件），后续一直在错误假设上打转？
  3. **执行（Execution）**：报错后是否真的根据 Traceback 改策略，而不是无意义微调重试？
  4. **验证与收尾（Verification）**：是否调了 `complete_task()`？`completed=True, tgc=0` 时核对 `eval_failures`，看是漏做子目标还是产生了多余副作用（删错/多发/多扣款）。

### 节点 3：归因 → 干预 → 复验闭环（严禁只改不验）

| 观察到的主要现象 | 优先排查方向 | 对应干预手段 |
|---|---|---|
| `runtime_error` 飙升 / 大批超时 | **Infra** | 检查 vLLM KV cache 并发、`APPWORLD_ENV_URLS` 端口数与沙箱存活状态 |
| `tool_loop_rate` 上升、成功轨迹轮数膨胀 | **Policy / Prompt / RL** | 核查是否 reward-only 强化了冗长探索；考虑调小 `max_turns` / 加强 KL 锚定 / 对比 `0 -> 1` 轨迹效率 |
| `token_loop_rate` 或 `unclosed_think` 上升 | **Training / Decoding** | 检查训练熵与 KL 曲线、调大 `kl_loss_coef` 或检查单轮 `4096` 上限是否截断长思考 |
| `1 -> 0` 退化题增多 | **Policy Drift** | 提前早停取更早 checkpoint，或适当提高 `kl_loss_coef`、减小学习率 |
| 训练集残余 `0%` 题（`n=16` 始终无正样本） | **Data / Capability** | 用 `--export-zero-pass-tasks` 导出题单（仅限训练集，**严禁碰 `val`/`test`**）→ 教师补采 / 轻量 SFT（带 Replay）→ 下一轮 RL（或针对残余难题临时设 `N_ROLLOUTS=32`） |

**每次改完配置/数据后，必须在同一 `val` 分布下重跑 `07_eval_checkpoint.py` + `08_analyze_bad_cases.py --baseline`，同时核对两件事**：
1. 原来的异常率（如 `tool_loop_rate`、`context_limit_rate`）是否真的下降；
2. 有没有引入新副作用（例如减少重复探索后，难题上是否过早放弃导致 `tgc` 下降）。

### 节点 4：人机协作审计（用 Agent 读 `triage.jsonl`）
- 先用 `audit_report.md` 里的 **Prompt A（假设驱动）** 让 Agent 针对已触发告警快速定位证据；
- 再单独跑一次 **Prompt B（开放式无先验）** 让 Agent 自由对比成功/失败与 `0 -> 1` / `1 -> 0` 轨迹，补盲预设规则覆盖不到的长尾模式；
- **人做最终拍板**：所有 Agent 结论必须核对它引用的具体 `turn_idx` 和 `eval_failures` 原文，确认无误后再决定调参或补数据。
