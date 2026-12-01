# Offline Collected AppWorld Datasets

Clean, verified (`TGC == 1.0` only) teacher trajectories collected via OpenAI Responses API (`reasoning.summary = detailed`, `encrypted_content` carried across turns, visible chatter stripped) plus the Stage 2 unseen RL Parquet split.

> `cot_proxy.schemas.read_jsonl` supports `.jsonl.gz` natively, so these files can be passed directly to `scripts/03_prepare_datasets.py` or decompressed with `gzip -dk`.

## Files & Verified Statistics

| File | Records | Unique Tasks | Turns | `reasoning.summary` Coverage | Teacher Models | Compressed Size |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `appworld_train.jsonl.gz` | 270 | 86 / 90 | 3890 | 90.1% | `{'codex/gpt-6.1-sol': 269, 'codex/gpt-6-luna': 1}` | 14.41 MB |
| `appworld_dev.jsonl.gz` | 171 | 56 / 57 | 2454 | 87.8% | `{'codex/gpt-6.1-sol': 169, 'codex/gpt-6-luna': 2}` | 8.96 MB |
| `sft_84tasks_raw.jsonl.gz` | 252 | 82 / 84 | 3536 | 88.2% | `{'codex/gpt-6.1-sol': 249, 'codex/gpt-6-luna': 3}` | 13.02 MB |
| `appworld_rl_unseen_48tasks.parquet` | 48 | 48 / 48 | — | — | Stage 2 RL unseen split | 0.0088 MB |

## Usage on GPU Cluster

```bash
# Format Stage 1 CoT-Proxy SFT dataset directly from the gzipped SFT split:
python scripts/03_prepare_datasets.py \
  --sft-config configs/sft_cot_proxy.yaml \
  --raw-teacher-jsonl datasets/offline/sft_84tasks_raw.jsonl.gz \
  --raw-replay-jsonl data/replay/train.jsonl
```
