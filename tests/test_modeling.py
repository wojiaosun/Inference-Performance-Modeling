from itertools import combinations, product
import math
import unittest

from modeling.communication import hit
from modeling.cost import expert_layer, unique_experts
from modeling.engine import analyze, GIB
from modeling.parallel import plans
from modeling.spec import DEFAULT_MODEL, DEFAULT_RUN, Model


def rows(n=8, **options):
    run = dict(DEFAULT_RUN, gpus=n, gpus_per_node=min(n, 8))
    run.update(options)
    return {r["name"]: r for r in analyze(DEFAULT_MODEL, run)["rows"]}


class ExpertTests(unittest.TestCase):
    def test_occupancy_by_enumeration(self):
        for b in (1, 2, 3):
            draws = list(product(list(combinations(range(4), 2)), repeat=b))
            actual = sum(len(set().union(*d)) for d in draws) / len(draws)
            self.assertAlmostEqual(unique_experts(4, 2, b), actual)
        self.assertEqual(unique_experts(128, 128, 1), 128)
        self.assertAlmostEqual(unique_experts(128, 8, 1), 8)

    def test_single_expert_layer(self):
        layer = expert_layer(Model.parse(DEFAULT_MODEL), 1)
        self.assertEqual(layer["flops"], 2 * 8 * 4718592)
        self.assertEqual(layer["read_bytes"], 8 * 9 * 2**20)
        self.assertEqual(layer["resident_bytes"] * 48 / GIB, 54)

    def test_destination_deduplication(self):
        self.assertAlmostEqual(hit(4, 2, 2), 5 / 6)
        self.assertEqual(hit(4, 4, 2), 1)
        self.assertAlmostEqual(hit(128, 8, 64), 1 - math.comb(64, 8) / math.comb(128, 8))


class DecodeTests(unittest.TestCase):
    def test_single_gpu_reference(self):
        for b, expected in [(1, 533), (8, 976), (32, 1801), (64, 2962)]:
            r = rows(1, batch=b)["1 GPU"]
            self.assertEqual(round(r["tokens_s"]), expected)
            self.assertEqual(r["bottleneck"], "hbm")
            self.assertEqual(r["times_ms"]["local"], 0)

    def test_context_and_reserve(self):
        a = rows(1)["1 GPU"]
        b = rows(1, context=4096)["1 GPU"]
        self.assertEqual(a["kv_read_bytes"], 6 * GIB)
        self.assertEqual(a["kv_read_bytes"] * 2, b["kv_read_bytes"])
        self.assertEqual(a["weights_bytes"], b["weights_bytes"])
        self.assertEqual(a["expert_flops"], b["expert_flops"])
        self.assertEqual(rows(1, reserve_gib=16)["1 GPU"]["issue"], "memory")
        self.assertIsNone(rows(1, batch=128)["1 GPU"]["tokens_s"])

    def test_two_gpu_accounting(self):
        r = rows(2)
        for name, value in (("TP2", 23.58), ("DP2", 34.77), ("EP2", 23.58)):
            self.assertAlmostEqual(r[name]["expert_read_bytes"] / GIB, value, places=2)
        self.assertEqual(r["DP2"]["ring_bytes"], 0)
        self.assertEqual(r["TP2"]["ring_bytes"], 2 * 48 * 32 * 2048 * 2)
        self.assertAlmostEqual(r["EP2"]["local_ep_bytes"] / 2**20, 5.9814, places=4)
        self.assertEqual(r["EP2"]["expert_flops"], r["TP2"]["expert_flops"])

    def test_partition(self):
        self.assertEqual(len(rows()), 10)
        for plan in plans(16, 8):
            self.assertEqual(plan.tp * plan.ep * plan.dp, 16)
            self.assertLessEqual(plan.tp, 8)
        self.assertEqual(rows(batch=3)["EP8"]["issue"], "batch")
        self.assertEqual(rows()["TP8"]["kv_read_bytes"], rows(4)["TP4"]["kv_read_bytes"])

    def test_topology_and_link(self):
        local = rows()["EP8"]
        split = rows(gpus_per_node=4, node_gbps=1)["EP8"]
        faster = rows(gpus_per_node=4, node_gbps=2)["EP8"]
        self.assertEqual(local["times_ms"]["network"], 0)
        self.assertEqual(local["weights_bytes"], split["weights_bytes"])
        self.assertEqual(local["expert_flops"], split["expert_flops"])
        self.assertAlmostEqual(local["local_ep_bytes"], split["local_ep_bytes"] + split["remote_ep_bytes"])
        self.assertEqual(split["bottleneck"], "network")
        self.assertAlmostEqual(faster["tokens_s"], 2 * split["tokens_s"])

    def test_hardware_and_scan(self):
        a = rows(1)["1 GPU"]
        b = rows(1, gpu="H200 SXM")["1 GPU"]
        self.assertAlmostEqual(b["tokens_s"] / a["tokens_s"], 4800 / 3350)
        data = analyze(DEFAULT_MODEL, dict(DEFAULT_RUN, batch=42))
        i = data["batches"].index(42)
        for row in data["rows"]:
            self.assertEqual(row["tokens_s"], row["curve"][i])

    def test_validation(self):
        for changes in ({"model_type": "other"}, {"decoder_sparse_step": 2},
                        {"num_experts_per_tok": 129}, {"quantization_config": {"bits": 4}},
                        {"head_dim": False}, {"num_key_value_heads": 3}):
            with self.assertRaises(ValueError):
                analyze(dict(DEFAULT_MODEL, **changes), DEFAULT_RUN)
        for changes in ({"gpus": 3}, {"gpus_per_node": 3}, {"node_gbps": 0},
                        {"context": 40960}, {"batch": -2}, {"reserve_gib": float("nan")}):
            with self.assertRaises(ValueError):
                analyze(DEFAULT_MODEL, dict(DEFAULT_RUN, **changes))
