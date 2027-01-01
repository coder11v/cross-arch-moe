"""Plot per-layer expert routing heatmap from router statistics."""

import os
from typing import Dict, List
import matplotlib.pyplot as plt


def plot_router_heatmap(
    routing_stats: Dict[int, List[float]],
    expert_names: List[str],
    out_path: str = "plots/router_heatmap.png",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    layers = sorted(routing_stats.keys())
    matrix = [routing_stats[l] for l in layers]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(expert_names)))
    ax.set_xticklabels(expert_names, rotation=20, ha="right")
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"Layer {l}" for l in layers])
    ax.set_title("CrossArchMoE Token Routing Fraction by Layer")
    fig.colorbar(im, ax=ax, label="Routing Fraction")

    for i in range(len(layers)):
        for j in range(len(expert_names)):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", color="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved router heatmap to {out_path}")


if __name__ == "__main__":
    # Quick smoke test with sample stats
    sample = {
        4: [0.40, 0.25, 0.20, 0.15],
        9: [0.25, 0.35, 0.25, 0.15],
        14: [0.20, 0.20, 0.40, 0.20],
        19: [0.15, 0.25, 0.25, 0.35],
    }
    plot_router_heatmap(sample, ["Qwen3 (Host)", "Gemma-3", "Llama-3.2", "Nemotron"])
