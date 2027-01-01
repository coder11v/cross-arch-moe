"""End-to-end forward/backward sanity test with dummy Qwen3, Gemma3, Llama3.2, and Nemotron MLPs."""

from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F

from configuration_cross_moe import CrossArchMoEConfig
from modeling_cross_moe import CrossArchMoEForCausalLM


class DummyGatedMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, act="silu"):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        g = F.gelu(g, approximate="tanh") if self.act == "gelu_pytorch_tanh" else F.silu(g)
        return self.down_proj(g * self.up_proj(x))


class DummyNemotronMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).pow(2))


class DummyLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.mlp = DummyGatedMLP(hidden_size, intermediate_size, act="silu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class DummyHostModel(nn.Module):
    def __init__(self, vocab_size: int = 1000, hidden_size: int = 1024, num_layers: int = 6):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([DummyLayer(hidden_size, 3072) for _ in range(num_layers)])
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
        return SimpleNamespace(loss=loss, logits=logits, past_key_values=None)


def main() -> None:
    cfg = CrossArchMoEConfig(
        host_hidden_size=1024,
        bridge_layer_indices=[1, 3],
        top_k=2,
    )
    host = DummyHostModel(hidden_size=1024, num_layers=6)
    expert_mlps = {
        idx: [
            ("google/gemma-3-1b-it", DummyGatedMLP(1152, 256, act="gelu_pytorch_tanh")),
            ("meta-llama/Llama-3.2-1B-Instruct", DummyGatedMLP(2048, 256, act="silu")),
            ("nvidia/Nemotron-Mini-4B-Instruct", DummyNemotronMLP(3072, 256)),
        ]
        for idx in cfg.bridge_layer_indices
    }

    model = CrossArchMoEForCausalLM(cfg, host, expert_mlps)
    input_ids = torch.randint(0, 1000, (2, 8))
    out = model(input_ids=input_ids, labels=input_ids)
    out.loss.backward()

    # Verify gradients: frozen host/experts have None, bridges/router have grads
    assert host.embed.weight.grad is None, "Host embedding should be frozen!"
    for block in model.moe_blocks:
        assert block.router.gate.weight.grad is not None, "Router gate should have grad!"
        for exp in block.experts[1:]:
            assert exp.w_in.weight.grad is not None, "Bridge w_in should have grad!"
            assert exp.w_out.weight.grad is not None, "Bridge w_out should have grad!"

    print("Dummy forward/backward test PASSED!")
    print(f"Total loss: {out.loss.item():.4f} | Aux loss: {out.aux_loss.item():.4f}")
    print(f"Router stats: {model.get_router_stats()}")


if __name__ == "__main__":
    main()
