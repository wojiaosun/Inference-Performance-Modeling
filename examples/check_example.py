"""Recompute the four hand-checkable dispatch matrices with Python 3."""
import json
from collections import Counter
from pathlib import Path


def main():
    data = json.loads(Path(__file__).with_name("two-ranks.json").read_text())
    n = len(data["rank_to_node"])
    for trace, batches in data["traces"].items():
        for placement, owner in data["placements"].items():
            matrix = [[0] * n for _ in range(n)]
            counts = Counter()
            for batch in batches:
                src = batch["source_rank"]
                for experts in batch["tokens"]:
                    counts.update(experts)
                    for dst in {owner[e] for e in experts} - {src}:
                        matrix[src][dst] += 1
            copies = sum(map(sum, matrix))
            actual = {"remote_copies": copies, "dispatch_matrix": matrix}
            if counts != {e: 2 for e in owner} or actual != data["expected"][trace][placement]:
                raise ValueError((trace, placement, counts, actual))
            print(f"{trace:6}  {placement}  {copies} remote copies  {matrix}")


if __name__ == "__main__":
    main()
