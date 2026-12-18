from __future__ import annotations
import argparse
from pathlib import Path
from simulation.engine import HORIZON_HOURS, LoRASocialSimulation, aggregate_tag_runs


def main():
    parser = argparse.ArgumentParser(description="LoRA-SFT vs Base LLM Social Simulation Runner")
    parser.add_argument("--mode", choices=["lora", "base", "aggregate"], default="lora")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8001/v1/chat/completions")
    parser.add_argument("--model-name", type=str, default="qwen3.5-9b-lora-sft")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--history-count", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fixture", type=Path, default=None)
    parser.add_argument("--horizon", type=float, default=HORIZON_HOURS)
    args = parser.parse_args()
    if args.base_dir is not None:
        base_dir = args.base_dir
    else:
        base_dir = Path(__file__).resolve().parent
    target_out = args.output_dir if args.output_dir is not None else base_dir / "result" / "rerun"
    fixture = (
        args.fixture if args.fixture is not None else base_dir / "data" / "fixture_shenzhou.json"
    )
    data_dir = args.data_dir if args.data_dir is not None else base_dir / "data" / "processed"
    if args.mode == "aggregate":
        aggregate_tag_runs(target_out, ["LLM_A_lora", "LLM_B_lora", "LLM_A_base_unaligned"])
        return
    sim = LoRASocialSimulation(
        fixture_path=fixture,
        output_dir=target_out,
        horizon=args.horizon,
        data_dir=data_dir,
        history_count=args.history_count,
    )
    if args.mode == "lora":
        plan = [("LLM_A_lora", "A_main"), ("LLM_B_lora", "B_source_downgraded")]
    else:
        plan = [("LLM_A_base_unaligned", "A_main")]
    for s_val in args.seeds:
        for run_tag, cond in plan:
            cond_dir = target_out / f"run_{run_tag}_s{s_val}"
            if (cond_dir / "summary.json").is_file() and (not args.overwrite):
                continue
            sim.run_condition(
                run_tag=run_tag,
                condition=cond,
                seed=s_val,
                vllm_url=args.vllm_url,
                model_name=args.model_name,
            )
    aggregate_tag_runs(target_out, ["LLM_A_lora", "LLM_B_lora", "LLM_A_base_unaligned"])


if __name__ == "__main__":
    main()
