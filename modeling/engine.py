"""Compare layout ceilings in a fixed global decode batch."""
from dataclasses import asdict

from .communication import traffic
from .cost import rank_cost
from .parallel import plans
from .spec import HARDWARE, Model, validate

GIB = 2**30


def estimate(model, run, plan):
    b, device = run["batch"], HARDWARE[run["gpu"]]
    result = {"name": plan.name, **asdict(plan), "tokens_s": None,
              "issue": plan.issue(model, b)}
    if result["issue"]:
        return result
    rank = rank_cost(model, plan, b, run["context"])
    comm = traffic(model, plan, rank["local_batch"], run["gpus_per_node"])
    total = rank["weights_bytes"] + rank["kv_capacity_bytes"] + run["reserve_gib"] * GIB
    capacity = device["memory_gb"] * 1e9
    result.update(rank, **comm, used_gib=total / GIB, capacity_gib=capacity / GIB)
    if total > capacity:
        result["issue"] = "memory"
        return result

    read = rank["expert_read_bytes"] + rank["projection_read_bytes"] + rank["kv_read_bytes"]
    times = {
        "hbm": read / (device["hbm_gbps"] * 1e6),
        "compute": (rank["expert_flops"] + rank["other_flops"]) / (device["bf16_tflops"] * 1e9),
        "local": (comm["ring_bytes"] + comm["local_ep_bytes"]) / (run["local_gbps"] * 1e6),
        "network": comm["remote_ep_bytes"] * run["gpus_per_node"] / (run["node_gbps"] * 1e6),
    }
    bound = max(times.values())
    result.update(times_ms=times, bottleneck=max(times, key=times.get),
                  step_ms=bound, tokens_s=b * 1000 / bound)
    return result


def analyze(config, run):
    model = Model.parse(config)
    validate(run, model)
    layouts = list(plans(run["gpus"], run["gpus_per_node"]))
    samples = sorted({1 << i for i in range(17) if 1 << i <= max(512, 2 * run["batch"])}
                     | {run["batch"]})
    rows = []
    for plan in layouts:
        row = estimate(model, run, plan)
        row["curve"] = [estimate(model, dict(run, batch=b), plan)["tokens_s"] for b in samples]
        rows.append(row)
    rows.sort(key=lambda r: -(r["tokens_s"] or 0))
    return {"run": run, "model": asdict(model), "hardware": HARDWARE[run["gpu"]],
            "batches": samples, "rows": rows, "assumptions": "BF16 decode / uniform top-k / optimistic overlap"}
