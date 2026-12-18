# Persona-Sandbox

## Environment

```bash
pip install -r requirements.txt
```

## Data layout

```text
Persona-Sandbox/
├── data/
│   ├── fixture_shenzhou.json
│   ├── weibo_opinion/
│   │   ├── user_profile.csv
│   │   ├── train_origin_weibo.csv
│   │   └── train_repost.csv
│   ├── event_posts/
│   │   └── post_details.csv
│   ├── processed/
│   │   ├── users_processed.parquet
│   │   ├── posts_processed.parquet
│   │   └── interactions_processed.parquet
│   └── lora_sft/
└── models/
    ├── Qwen3.5-9B/
    └── Qwen3.5-9B-Social-SFT/
```

`data/fixture_shenzhou.json` is included in this package. Raw data and model weights are not included.

## Running

This package does not start the LLM service. Start an OpenAI-compatible vLLM server yourself, and make sure that:

- the served model name matches `--model-name` (default: `qwen3.5-9b-lora-sft`),
- the server endpoint matches `--vllm-url` (default: `http://127.0.0.1:8001/v1/chat/completions`).

Then run the main experiment (default seeds: 42, 43, 44):

```bash
python run_shenzhou.py --mode lora \
  --data-dir data/processed \
  --fixture data/fixture_shenzhou.json \
  --output-dir result/rerun \
  --horizon 72
```

To rebuild from raw data, run the following commands in order:

```bash
python -m preprocessing.data.preprocess
python -m preprocessing.data.clustering
python preprocessing/adaptive_event_sampler.py
python training/build_lora_sft_dataset.py
python training/train_and_merge_lora.py
```

Results are saved under `result/`: `lora_sft/` contains the LoRA-SFT A/B runs (seeds 42, 43, 44), and `untuned_base/` contains the untuned-base comparison. Each run directory stores the raw `llm_raw_audit_log.jsonl.gz`.
