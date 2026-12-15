import argparse
import json

from .engine import analyze
from .spec import CONFIG, read

parser = argparse.ArgumentParser(description="Compare analytical BF16 decode throughput ceilings")
parser.add_argument("--model", default=CONFIG / "qwen3-30b-a3b.json")
parser.add_argument("--run", default=CONFIG / "decode.json")
parser.add_argument("--json", action="store_true")
args = parser.parse_args()
try:
    report = analyze(read(args.model), read(args.run))
except (OSError, ValueError) as exc:
    parser.error(str(exc))
if args.json:
    print(json.dumps(report, indent=2, ensure_ascii=False))
else:
    print(report["assumptions"])
    print(f"{'Plan':<22} {'Ceiling tok/s':>14} {'Step ms':>9} {'GiB/rank':>10}  Limit")
    for r in report["rows"]:
        if r["issue"]:
            print(f"{r['name']:<22}  infeasible: {r['issue']}")
        else:
            print(f"{r['name']:<22} {r['tokens_s']:14,.1f} {r['step_ms']:9.3f} "
                  f"{r['used_gib']:10.2f}  {r['bottleneck']}")
