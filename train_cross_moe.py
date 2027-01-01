"""Training script for CrossArchMoE (freezes host & expert MLPs, trains bridges + router)."""

import csv
import os
from typing import Dict, List, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from configuration_cross_moe import CrossArchMoEConfig
from modeling_cross_moe import CrossArchMoEForCausalLM


def extract_expert_mlps(
    expert_ids: List[str],
    bridge_layers: List[int],
    host_num_layers: int,
    dtype=torch.bfloat16,
) -> Dict[int, List[Tuple[str, torch.nn.Module]]]:
    """Load each expert, extract only the needed MLP blocks, and free the rest."""
    mlps_by_layer: Dict[int, List[Tuple[str, torch.nn.Module]]] = {i: [] for i in bridge_layers}

    for model_id in expert_ids:
        print(f"Loading expert MLPs from {model_id}...")
        expert_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map="cpu", trust_remote_code=True
        )
        expert_layers = expert_model.model.layers
        n_exp = len(expert_layers)

        for host_idx in bridge_layers:
            # Proportional depth mapping
            exp_idx = min(n_exp - 1, round(host_idx * (n_exp - 1) / max(1, host_num_layers - 1)))
            mlps_by_layer[host_idx].append((model_id, expert_layers[exp_idx].mlp))

        del expert_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return mlps_by_layer


def save_trainable_checkpoint(model: CrossArchMoEForCausalLM, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model.config.save_pretrained(out_dir)
    trainable_state = {
        k: v.cpu() for k, v in model.state_dict().items() if any(
            t in k for t in ("w_in", "w_out", "norm_in", "alpha", "router")
        )
    }
    torch.save(trainable_state, os.path.join(out_dir, "bridge_router_weights.pt"))
    print(f"Saved trainable bridge/router weights ({len(trainable_state)} tensors) to {out_dir}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    cfg = CrossArchMoEConfig()
    tokenizer = AutoTokenizer.from_pretrained(cfg.host_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    host_model = AutoModelForCausalLM.from_pretrained(
        cfg.host_model_id, torch_dtype=dtype, trust_remote_code=True
    )
    expert_mlps = extract_expert_mlps(
        cfg.expert_model_ids,
        cfg.bridge_layer_indices,
        len(host_model.model.layers),
        dtype=dtype,
    )

    model = CrossArchMoEForCausalLM(cfg, host_model, expert_mlps).to(device=device, dtype=dtype)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    train_count = sum(p.numel() for p in trainable_params)
    print(f"Trainable params: {train_count:,} / {total_params:,} ({100 * train_count / total_params:.2f}%)")

    optimizer = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=0.01)

    os.makedirs("results", exist_ok=True)
    log_path = "results/train_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "aux_loss", "layer_routing"])

        # Minimal placeholder training loop (replace with your dataset loader)
        sample_texts = [
            "Question: If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer: Yes.",
            "Question: Solve 17 * 24 step by step. Answer: 408.",
        ]
        model.train()
        for step in range(1, 11):
            batch = tokenizer(sample_texts, return_tensors="pt", padding=True, truncation=True).to(device)
            outputs = model(**batch, labels=batch["input_ids"])
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            stats = model.get_router_stats()
            writer.writerow([step, f"{loss.item():.4f}", f"{outputs.aux_loss.item():.4f}", str(stats)])
            print(f"Step {step:02d} | loss={loss.item():.4f} | aux={outputs.aux_loss.item():.4f}")

    save_trainable_checkpoint(model, "checkpoints/cross_arch_moe_bridges")


if __name__ == "__main__":
    main()
