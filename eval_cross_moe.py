"""Evaluation harness comparing Base Host vs CrossArchMoE."""

import csv
import os
import time
import torch


def log_benchmark_row(
    csv_path: str,
    model_name: str,
    accuracy: float,
    tokens_per_sec: float,
    avg_loss: float,
) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["model", "accuracy", "tokens_per_sec", "avg_loss"])
        writer.writerow([model_name, f"{accuracy:.4f}", f"{tokens_per_sec:.2f}", f"{avg_loss:.4f}"])


@torch.no_grad()
def evaluate_throughput(model, input_ids: torch.Tensor, steps: int = 5) -> float:
    model.eval()
    t0 = time.perf_counter()
    for _ in range(steps):
        _ = model(input_ids=input_ids)
    dt = time.perf_counter() - t0
    total_tokens = input_ids.numel() * steps
    return total_tokens / max(dt, 1e-6)


if __name__ == "__main__":
    print("Run evaluate_throughput() from your Colab evaluation notebook or extend with your task dataset.")
