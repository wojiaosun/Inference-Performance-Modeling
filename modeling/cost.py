"""BF16 projection, attention and routed expert costs, per rank per decode step."""
from math import expm1, log1p


def unique_experts(experts, k, tokens):
    if k == experts:
        return float(experts)
    return -experts * expm1(tokens * log1p(-k / experts))


def expert_layer(m, tokens):
    width = 3 * m.hidden_size * m.moe_intermediate_size
    active = unique_experts(m.num_experts, m.num_experts_per_tok, tokens)
    return dict(active=active, resident_bytes=2 * width * m.num_experts,
                read_bytes=2 * width * active, flops=2 * width * tokens * m.num_experts_per_tok)


def rank_cost(m, plan, batch, context):
    tp, ep, dp = plan.tp, plan.ep, plan.dp
    group_tokens = batch // dp
    local_batch = group_tokens // ep
    expert = expert_layer(m, group_tokens)
    layers, h = m.num_hidden_layers, m.hidden_size
    q = m.num_attention_heads // tp * m.head_dim
    kv = max(1, m.num_key_value_heads // tp) * m.head_dim
    # Replicate KV heads for TP > KV heads. Router and LM head are replicated.
    projections = layers * (2 * h * (q + kv) + h * m.num_experts) + h * m.vocab_size
    cached = 2 * layers * local_batch * context * kv * 2
    dot_products = 4 * local_batch * layers * q * (context + 1)
    factor = layers / (tp * ep)
    return {
        "active_experts": expert["active"], "local_batch": local_batch,
        "weights_bytes": expert["resident_bytes"] * factor + 2 * (projections + h * m.vocab_size),
        "expert_read_bytes": expert["read_bytes"] * factor,
        "projection_read_bytes": 2 * projections, "kv_read_bytes": cached,
        "kv_capacity_bytes": cached + 4 * layers * local_batch * kv,
        "expert_flops": expert["flops"] * factor,
        "other_flops": 2 * local_batch * projections + dot_products,
    }
