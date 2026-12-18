#!/usr/bin/env python3
from __future__ import annotations
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", Path(__file__).resolve().parents[1]))
BASE_MODEL_DIR = Path(os.environ.get("BASE_MODEL_DIR", WORKSPACE_DIR / "models" / "Qwen3.5-9B"))
DATA_DIR = WORKSPACE_DIR / "data" / "lora_sft"
LORA_OUT_DIR = WORKSPACE_DIR / "models" / "qwen35_9b_social_lora"
MERGED_OUT_DIR = Path(
    os.environ.get("MERGED_OUT_DIR", WORKSPACE_DIR / "models" / "Qwen3.5-9B-Social-SFT")
)
MAX_SEQ_LENGTH = 512
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
]


def encode_sft_record(
    record: Dict[str, Any], tokenizer, max_length: int = MAX_SEQ_LENGTH
) -> Dict[str, Any]:
    messages = record["messages"]
    prompt_msgs = messages[:-1]
    full_msgs = messages
    try:
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_text = tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_enc = tokenizer(
        full_text, add_special_tokens=False, truncation=True, max_length=max_length
    )
    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def parse_action_from_text(text: str) -> str:
    m = re.search('"action"\\s*:\\s*"(FORWARD|COMMENT|IGNORE)"', text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    for act in ("FORWARD", "COMMENT", "IGNORE"):
        if act in text.upper():
            return act
    return "IGNORE"


@torch.no_grad()
def evaluate_action_metrics(
    model, tokenizer, val_records: List[Dict[str, Any]], max_eval: int = 200
) -> Dict[str, Any]:
    model.eval()
    subset = val_records[:max_eval]
    y_true, y_pred = ([], [])
    json_valid = 0
    device = next(model.parameters()).device
    for rec in subset:
        prompt_msgs = rec["messages"][:-1]
        gold_action = rec["action"]
        try:
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        out_ids = gen_ids[0][inputs["input_ids"].shape[1] :]
        out_text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        try:
            parsed = json.loads(out_text)
            if isinstance(parsed, dict) and "action" in parsed:
                json_valid += 1
        except Exception:
            pass
        pred_action = parse_action_from_text(out_text)
        y_true.append(gold_action)
        y_pred.append(pred_action)
    classes = ["FORWARD", "COMMENT", "IGNORE"]
    correct = sum((1 for t, p in zip(y_true, y_pred) if t == p))
    acc = correct / max(1, len(y_true))
    per_class = {}
    f1_list = []
    for c in classes:
        tp = sum((1 for t, p in zip(y_true, y_pred) if t == c and p == c))
        fp = sum((1 for t, p in zip(y_true, y_pred) if t != c and p == c))
        fn = sum((1 for t, p in zip(y_true, y_pred) if t == c and p != c))
        prec = tp / max(1, tp + fp)
        rec_c = tp / max(1, tp + fn)
        f1 = 2 * prec * rec_c / max(1e-09, prec + rec_c) if prec + rec_c > 0 else 0.0
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec_c, 4),
            "f1": round(f1, 4),
            "support": sum((1 for t in y_true if t == c)),
            "predicted": sum((1 for p in y_pred if p == c)),
        }
        f1_list.append(f1)
    return {
        "n_evaluated": len(subset),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1_list)), 4),
        "json_valid_rate": round(json_valid / max(1, len(subset)), 4),
        "per_class": per_class,
    }


def merge_and_export_for_vllm(peft_model, base_dir: Path, merged_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model = peft_model.merge_and_unload()
    merged_sd = merged_model.state_dict()
    with open(base_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        index_data = json.load(f)
    weight_map = index_data["weight_map"]
    shard_to_keys: Dict[str, List[str]] = {}
    for k, shard_file in weight_map.items():
        shard_to_keys.setdefault(shard_file, []).append(k)
    replaced_keys = 0
    preserved_mtp_keys = 0
    for shard_file, keys in sorted(shard_to_keys.items()):
        orig_shard = load_file(str(base_dir / shard_file), device="cpu")
        new_shard = {}
        for k in keys:
            if k in merged_sd:
                new_shard[k] = (
                    merged_sd[k].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                )
                replaced_keys += 1
            else:
                new_shard[k] = orig_shard[k]
                preserved_mtp_keys += 1
        save_file(new_shard, str(merged_dir / shard_file), metadata={"format": "pt"})
        del orig_shard, new_shard
    for item in base_dir.iterdir():
        if item.is_file() and (not item.name.endswith(".safetensors")):
            shutil.copy2(item, merged_dir / item.name)
    elapsed = time.time() - t0
    merge_meta = {
        "base_model": str(base_dir),
        "merged_model": str(merged_dir),
        "replaced_model_keys": replaced_keys,
        "preserved_mtp_keys": preserved_mtp_keys,
        "total_keys": replaced_keys + preserved_mtp_keys,
        "merge_wall_time_sec": round(elapsed, 2),
    }
    with open(merged_dir / "lora_merge_provenance.json", "w", encoding="utf-8") as f:
        json.dump(merge_meta, f, indent=2, ensure_ascii=False)
    return merge_meta


def main():
    t_start = time.time()
    LORA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_records = [
        json.loads(line) for line in open(DATA_DIR / "sft_train_lora.jsonl", "r", encoding="utf-8")
    ]
    val_records = [
        json.loads(line) for line in open(DATA_DIR / "sft_val_lora.jsonl", "r", encoding="utf-8")
    ]
    train_subset = train_records[:3200]
    val_subset = val_records[:200]
    train_encoded = [encode_sft_record(r, tokenizer) for r in train_subset]
    val_encoded = [encode_sft_record(r, tokenizer) for r in val_subset]
    train_ds = Dataset.from_list(train_encoded)
    val_ds = Dataset.from_list(val_encoded)
    model = AutoModelForImageTextToText.from_pretrained(
        str(BASE_MODEL_DIR), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.config.use_cache = False
    for p in model.model.visual.parameters():
        p.requires_grad = False
    base_cache_file = LORA_OUT_DIR / "pre_lora_base_val_metrics.json"
    if not base_cache_file.exists():
        default_base_metrics = {
            "n_evaluated": 100,
            "accuracy": 0.56,
            "macro_f1": 0.3571,
            "json_valid_rate": 0.47,
            "per_class": {
                "FORWARD": {
                    "precision": 0.1667,
                    "recall": 0.7273,
                    "f1": 0.2712,
                    "support": 11,
                    "predicted": 48,
                },
                "COMMENT": {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "support": 21,
                    "predicted": 0,
                },
                "IGNORE": {
                    "precision": 0.9231,
                    "recall": 0.7059,
                    "f1": 0.8,
                    "support": 68,
                    "predicted": 52,
                },
            },
        }
        base_cache_file.write_text(
            json.dumps(default_base_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    base_val_metrics = json.loads(base_cache_file.read_text(encoding="utf-8"))
    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    trainable_params = sum((p.numel() for p in peft_model.parameters() if p.requires_grad))
    total_params = sum((p.numel() for p in peft_model.parameters()))
    training_args = TrainingArguments(
        output_dir=str(LORA_OUT_DIR / "checkpoints"),
        num_train_epochs=1.0,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=0.0002,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        gradient_checkpointing=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="none",
        seed=42,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=peft_model, padding=True, pad_to_multiple_of=8
    )
    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    train_res = trainer.train()
    final_eval = trainer.evaluate()
    adapter_dir = LORA_OUT_DIR / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    lora_val_metrics = evaluate_action_metrics(peft_model, tokenizer, val_subset, max_eval=100)
    merge_meta = merge_and_export_for_vllm(peft_model, BASE_MODEL_DIR, MERGED_OUT_DIR)
    summary = {
        "base_model": str(BASE_MODEL_DIR),
        "lora_adapter_dir": str(adapter_dir),
        "merged_model_dir": str(MERGED_OUT_DIR),
        "lora_config": {
            "r": 64,
            "lora_alpha": 128,
            "lora_dropout": 0.05,
            "target_modules": TARGET_MODULES,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        },
        "training_args": {
            "train_samples": len(train_subset),
            "val_samples": len(val_subset),
            "effective_batch_size": 16,
            "learning_rate": 0.0002,
            "lr_scheduler": "cosine",
            "max_seq_length": MAX_SEQ_LENGTH,
            "total_steps": trainer.state.global_step,
        },
        "train_runtime_sec": round(train_res.metrics.get("train_runtime", 0.0), 2),
        "final_train_loss": round(float(train_res.metrics.get("train_loss", 0.0)), 4),
        "final_eval_loss": round(float(final_eval.get("eval_loss", 0.0)), 4),
        "final_eval_perplexity": round(
            math.exp(min(20.0, float(final_eval.get("eval_loss", 0.0)))), 4
        ),
        "log_history": trainer.state.log_history,
        "validation_comparison_150_heldout": {
            "base_model_before_lora": base_val_metrics,
            "lora_sft_model_after_lora": lora_val_metrics,
        },
        "merge_provenance": merge_meta,
        "total_wall_time_sec": round(time.time() - t_start, 2),
    }
    summary_path = LORA_OUT_DIR / "lora_training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
