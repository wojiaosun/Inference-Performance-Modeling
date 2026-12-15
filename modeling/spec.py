"""Input contracts. The engine only models full-attention, all-routed layers."""
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


HARDWARE = read(CONFIG / "hardware.json")
DEFAULT_MODEL = read(CONFIG / "qwen3-30b-a3b.json")
DEFAULT_RUN = read(CONFIG / "decode.json")


def integer(obj, key, limit=10**7):
    value = obj.get(key)
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"{key} must be an integer in [1, {limit}]")
    return value


@dataclass(frozen=True)
class Model:
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_hidden_layers: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    vocab_size: int
    max_position_embeddings: int

    @classmethod
    def parse(cls, obj):
        if not isinstance(obj, dict) or obj.get("model_type") != "qwen3_moe":
            raise ValueError("Expected a Qwen3 MoE config.json (model_type=qwen3_moe)")
        if (obj.get("decoder_sparse_step", 1) != 1 or obj.get("mlp_only_layers")
                or obj.get("use_sliding_window") or obj.get("quantization_config")
                or obj.get("tie_word_embeddings") or obj.get("n_shared_experts")):
            raise ValueError("Requires untied, unquantized, full-attention MoE layers without shared experts")
        model = cls(**{f.name: integer(obj, f.name) for f in fields(cls)})
        if model.num_experts > 65536 or model.num_experts_per_tok > min(256, model.num_experts):
            raise ValueError("Require K <= E, K <= 256 and E <= 65536")
        if model.num_attention_heads % model.num_key_value_heads:
            raise ValueError("KV heads must divide query heads")
        return model


def validate(run, model):
    if not isinstance(run, dict) or set(run) != set(DEFAULT_RUN):
        raise ValueError("Expected the same run fields as configs/decode.json")
    if not isinstance(run["gpu"], str) or run["gpu"] not in HARDWARE:
        raise ValueError("Unknown GPU")
    count = integer(run, "gpus", 64)
    local = integer(run, "gpus_per_node", 8)
    if count % local or count & (count - 1):
        raise ValueError("Use power-of-two GPU counts with equally populated nodes")
    integer(run, "batch", 65536)
    integer(run, "context", model.max_position_embeddings - 1)
    for key in ("local_gbps", "node_gbps", "reserve_gib"):
        x = run[key]
        low = 0 if key == "reserve_gib" else 0.001
        if type(x) not in (int, float) or not low <= x <= 1e6 or not math.isfinite(x):
            raise ValueError(f"Invalid {key}")
