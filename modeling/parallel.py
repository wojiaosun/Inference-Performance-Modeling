"""Contiguous TP lanes inside each EP group, replicated over independent DP."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    tp: int
    ep: int
    dp: int

    @property
    def name(self):
        parts = [f"{k}{v}" for k, v in (("TP", self.tp), ("EP", self.ep), ("DP", self.dp)) if v > 1]
        return " × ".join(parts) or "1 GPU"

    def issue(self, m, batch):
        if batch % (self.ep * self.dp):
            return "batch"
        if m.num_experts % self.ep or m.moe_intermediate_size % self.tp:
            return "experts"
        if m.num_attention_heads % self.tp:
            return "heads"
        kv = m.num_key_value_heads
        if max(kv, self.tp) % min(kv, self.tp):
            return "kv"
        return None


def plans(count, local):
    for tp in range(1, local + 1):
        if local % tp:
            continue
        for ep in range(1, count // tp + 1):
            if count % (tp * ep) == 0:
                yield Plan(tp, ep, count // (tp * ep))
