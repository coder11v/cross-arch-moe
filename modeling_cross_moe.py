"""Cross-Architecture Bridge MoE model implementation."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from configuration_cross_moe import CrossArchMoEConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


class BridgeExpert(nn.Module):
    """Wraps a frozen external MLP block with trainable W_in / W_out linear bridges."""

    def __init__(
        self,
        expert_mlp: nn.Module,
        host_dim: int,
        expert_dim: int,
        init_scale: float = 0.1,
    ):
        super().__init__()
        self.expert_mlp = expert_mlp
        for p in self.expert_mlp.parameters():
            p.requires_grad = False

        self.w_in = nn.Linear(host_dim, expert_dim, bias=False)
        self.norm_in = RMSNorm(expert_dim)
        self.w_out = nn.Linear(expert_dim, host_dim, bias=False)
        self.alpha = nn.Parameter(torch.tensor(init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm_in(self.w_in(x))
        with torch.no_grad():
            # Keep frozen expert in eval mode; gradients still flow through h -> w_in
            pass
        h = self.expert_mlp(h)
        return self.alpha * self.w_out(h)


class RouterGate(nn.Module):
    """Top-k token router with Switch-style load-balancing auxiliary loss."""

    def __init__(self, host_dim: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.gate = nn.Linear(host_dim, num_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [batch, seq, host_dim]
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)  # [B, S, E]
        top_k_weights, top_k_indices = torch.topk(probs, self.top_k, dim=-1)
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # Load-balancing loss: E * sum(f_i * P_i)
        flat_probs = probs.view(-1, self.num_experts)
        flat_idx = top_k_indices[..., 0].view(-1)
        one_hot = F.one_hot(flat_idx, num_classes=self.num_experts).float()
        f_i = one_hot.mean(dim=0)
        p_i = flat_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(f_i * p_i)

        return top_k_weights, top_k_indices, aux_loss, f_i.detach()


class CrossArchMoEBlock(nn.Module):
    """Replaces a host MLP layer with a routed mixture of host + bridged external MLPs."""

    def __init__(
        self,
        host_mlp: nn.Module,
        bridged_experts: List[BridgeExpert],
        host_dim: int,
        top_k: int = 2,
        use_shared_host_expert: bool = True,
    ):
        super().__init__()
        self.use_shared_host_expert = use_shared_host_expert
        for p in host_mlp.parameters():
            p.requires_grad = False

        experts = []
        if use_shared_host_expert:
            experts.append(host_mlp)
        experts.extend(bridged_experts)

        self.experts = nn.ModuleList(experts)
        self.router = RouterGate(host_dim, len(self.experts), top_k=top_k)
        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_routing_frac: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights, indices, aux_loss, routing_frac = self.router(x)
        self.last_aux_loss = aux_loss
        self.last_routing_frac = routing_frac

        # Compute weighted sum over selected top-k experts
        out = torch.zeros_like(x)
        for k in range(self.router.top_k):
            expert_idx = indices[..., k]  # [B, S]
            w = weights[..., k].unsqueeze(-1)  # [B, S, 1]
            for e_id, expert in enumerate(self.experts):
                mask = (expert_idx == e_id).unsqueeze(-1)
                if mask.any():
                    out = out + mask.to(x.dtype) * w * expert(x)
        return out


@dataclass
class CrossArchMoEOutput(CausalLMOutputWithPast):
    aux_loss: Optional[torch.Tensor] = None


class CrossArchMoEForCausalLM(PreTrainedModel):
    config_class = CrossArchMoEConfig

    def __init__(
        self,
        config: CrossArchMoEConfig,
        host_model: nn.Module,
        expert_mlps_by_layer: Optional[Dict[int, List[Tuple[str, nn.Module]]]] = None,
    ):
        super().__init__(config)
        self.host_model = host_model
        for p in self.host_model.parameters():
            p.requires_grad = False

        self.moe_blocks: List[CrossArchMoEBlock] = []
        if expert_mlps_by_layer:
            self._inject_bridges(expert_mlps_by_layer)

    def _inject_bridges(
        self, expert_mlps_by_layer: Dict[int, List[Tuple[str, nn.Module]]]
    ) -> None:
        layers = self.host_model.model.layers
        for layer_idx, expert_list in expert_mlps_by_layer.items():
            host_mlp = layers[layer_idx].mlp
            bridged = [
                BridgeExpert(
                    expert_mlp=mlp,
                    host_dim=self.config.host_hidden_size,
                    expert_dim=self.config.expert_hidden_sizes[name],
                    init_scale=self.config.bridge_init_scale,
                )
                for name, mlp in expert_list
            ]
            moe_block = CrossArchMoEBlock(
                host_mlp=host_mlp,
                bridged_experts=bridged,
                host_dim=self.config.host_hidden_size,
                top_k=self.config.top_k,
                use_shared_host_expert=self.config.use_shared_host_expert,
            )
            layers[layer_idx].mlp = moe_block
            self.moe_blocks.append(moe_block)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> CrossArchMoEOutput:
        outputs = self.host_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )
        aux_losses = [b.last_aux_loss for b in self.moe_blocks if b.last_aux_loss is not None]
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else torch.tensor(0.0, device=input_ids.device)

        total_loss = outputs.loss
        if total_loss is not None:
            total_loss = total_loss + self.config.router_aux_loss_coef * aux_loss

        return CrossArchMoEOutput(
            loss=total_loss,
            logits=outputs.logits,
            past_key_values=getattr(outputs, "past_key_values", None),
            aux_loss=aux_loss,
        )

    def get_router_stats(self) -> Dict[int, List[float]]:
        stats = {}
        for idx, block in zip(self.config.bridge_layer_indices, self.moe_blocks):
            if block.last_routing_frac is not None:
                stats[idx] = block.last_routing_frac.cpu().tolist()
        return stats
