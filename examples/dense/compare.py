"""Educational single-step model. No calibration or GPU required."""
import json
from pathlib import Path


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


def ring(payload, ranks, comm):
    if comm["algorithm"] != "ring_all_reduce":
        raise ValueError("Only ring all-reduce is modeled")
    rounds = 2 * (ranks - 1)
    sent = rounds * payload / ranks
    time_us = rounds * comm["startup_us"] + sent / (comm["effective_one_way_GB_s"] * 1000)
    return sent, time_us


def estimate(model, hw, workload, layout, comm):
    tp, dp = layout["tp"], layout["dp"]
    batch = workload["global_active_sequences"]
    q, kv, dim = model["query_heads"], model["kv_heads"], model["head_dim"]
    h, layers, width = model["hidden_size"], model["layers"], model["ffn_width"]
    if workload["phase"] != "decode" or workload["new_tokens_per_sequence"] != 1:
        raise ValueError("Only single-token decode is modeled")
    if hw["nodes"] != 1 or tp < 1 or dp < 1 or tp * dp != hw["devices_per_node"]:
        raise ValueError("Use all devices in one node with positive TP and DP")
    if batch % dp or q % tp or kv % tp or width % tp or q % kv or h != q * dim:
        raise ValueError("This example requires even sharding without KV replication")

    local_batch = batch // dp
    # Q, K, V and output projections, plus gate, up and down projections.
    elements = layers * (2 * h * (q + kv) * dim + 3 * h * width)
    weights = elements * model["weight_bytes"] // tp
    cache = (2 * layers * local_batch * workload["cached_tokens_per_sequence"]
             * (kv // tp) * dim * model["kv_bytes"])
    # Two row-parallel output reductions per block, no sequence parallelism.
    payload = local_batch * h * model["activation_bytes"]
    sent, time_us = ring(payload, tp, comm)
    return (weights / 2**30, cache / 2**30, weights / (hw["peak_hbm_GB_s"] * 1e6),
            2 * layers * sent / 2**20, 2 * layers * time_us / 1000)


if __name__ == "__main__":
    for plan in read("parallel"):
        metrics = estimate(read("model"), read("hardware"), read("workload"),
                           plan, read("communication"))
        print(f"TP{plan['tp']} DP{plan['dp']}  "
              "weights=%.3f GiB  KV=%.1f GiB  weight_read=%.3f ms  "
              "sent=%.1f MiB  ring=%.3f ms" % metrics)
