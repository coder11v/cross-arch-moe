"""Inspect Hugging Face model configs without downloading full weights."""

import argparse
from transformers import AutoConfig

DEFAULT_MODELS = [
    ("Host (Qwen3)", "Qwen/Qwen3-0.6B"),
    ("Expert 1 (Gemma-3)", "google/gemma-3-1b-it"),
    ("Expert 2 (Llama-3.2)", "meta-llama/Llama-3.2-1B-Instruct"),
    ("Expert 3 (Nemotron)", "nvidia/Nemotron-Mini-4B-Instruct"),
]


def inspect_model(label: str, model_id: str) -> None:
    print(f"\n=== {label}: {model_id} ===")
    try:
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        # Some multimodal configs (like Gemma3) nest text_config
        text_cfg = getattr(cfg, "text_config", cfg)
        print(f"  model_type:        {getattr(text_cfg, 'model_type', 'unknown')}")
        print(f"  hidden_size:       {getattr(text_cfg, 'hidden_size', 'unknown')}")
        print(f"  intermediate_size: {getattr(text_cfg, 'intermediate_size', 'unknown')}")
        print(f"  num_hidden_layers: {getattr(text_cfg, 'num_hidden_layers', 'unknown')}")
        print(f"  hidden_act:        {getattr(text_cfg, 'hidden_act', 'unknown')}")
    except Exception as e:
        print(f"  [Skipped / Auth needed]: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect HF model configs for CrossArchMoE.")
    parser.add_argument("--models", nargs="*", help="Optional list of HF model IDs.")
    args = parser.parse_args()

    if args.models:
        for m in args.models:
            inspect_model("Custom", m)
    else:
        for label, m in DEFAULT_MODELS:
            inspect_model(label, m)


if __name__ == "__main__":
    main()
