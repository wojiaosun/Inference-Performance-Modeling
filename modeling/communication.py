"""Mean one-way injection per step. No latency, congestion or protocol overhead."""
from math import prod


def hit(experts, k, owned):
    # Sampling without replacement. A token sends once to each remote EP rank.
    if k > experts - owned:
        return 1.0
    return 1 - prod((experts - owned - j) / (experts - j) for j in range(k))


def traffic(m, plan, local_batch, local_gpus):
    tp, ep = plan.tp, plan.ep
    payload = local_batch * m.hidden_size * 2 * m.num_hidden_layers
    # Attention output and expert output, after combining the partial outputs.
    ring = 2 * payload * 2 * (tp - 1) / tp
    one_peer = payload * hit(m.num_experts, m.num_experts_per_tok, m.num_experts // ep)
    near = min(ep, local_gpus // tp)
    # Dispatch and reverse combine, per TP lane. No cross-lane deduplication.
    intra = 2 * (near - 1) * one_peer
    inter = 2 * (ep - near) * one_peer
    return {"ring_bytes": ring, "local_ep_bytes": intra, "remote_ep_bytes": inter}
