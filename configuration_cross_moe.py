"""Configuration for CrossArchMoE."""

from typing import Dict, List, Optional
from transformers import PretrainedConfig


class CrossArchMoEConfig(PretrainedConfig):
    model_type = "cross_arch_moe"

    def __init__(
        self,
        host_model_id: str = "Qwen/Qwen3-0.6B",
        expert_model_ids: Optional[List[str]] = None,
        host_hidden_size: int = 1024,
        expert_hidden_sizes: Optional[Dict[str, int]] = None,
        bridge_layer_indices: Optional[List[int]] = None,
        top_k: int = 2,
        router_aux_loss_coef: float = 0.01,
        use_shared_host_expert: bool = True,
        bridge_init_scale: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.host_model_id = host_model_id
        self.expert_model_ids = expert_model_ids or [
            "google/gemma-3-1b-it",
            "meta-llama/Llama-3.2-1B-Instruct",
            "nvidia/Nemotron-Mini-4B-Instruct",
        ]
        self.host_hidden_size = host_hidden_size
        self.expert_hidden_sizes = expert_hidden_sizes or {
            "google/gemma-3-1b-it": 1152,
            "meta-llama/Llama-3.2-1B-Instruct": 2048,
            "nvidia/Nemotron-Mini-4B-Instruct": 3072,
        }
        # Evenly spaced layers in Qwen3-0.6B (28 layers total)
        self.bridge_layer_indices = bridge_layer_indices or [4, 9, 14, 19, 24]
        self.top_k = top_k
        self.router_aux_loss_coef = router_aux_loss_coef
        self.use_shared_host_expert = use_shared_host_expert
        self.bridge_init_scale = bridge_init_scale
        self.num_experts = len(self.expert_model_ids) + (1 if use_shared_host_expert else 0)
