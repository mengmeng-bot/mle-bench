"""Profile an MLAgentBench run's time/token consumption.

MLAgentBench is a ReAct tool-agent, so it has no AIDE-style
codegen/exec/feedback phase markers. What we CAN measure reliably:

  - per-call LLM time + tokens, from the [llm-timing] lines our LLM.py patch
    prints (they land in run.log via the container-stdout stream).
  - total wall-clock, from run.log's first/last timestamps.
  - everything else (tool/script execution + agent overhead) as wall - LLM.

So unlike profile_run.py (which splits codegen vs exec from AIDE's logs),
here "exec_other" is everything that is NOT an LLM call. That's the honest
granularity available without parsing MLAgentBench's bespoke action log.

Usage:
    python experiments/profile_mlab.py <run_dir|run_group> [--summary-csv f]
"""

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

TS = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\]")
TIMING = re.compile(
    r"\[llm-timing\] model=(\S+) req_time=([\d.]+) "
    r"in_tok=(\d+) out_tok=(\d+)"
)


def _t(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f").timestamp()


def profile(run_dir: Path) -> dict | None:
    log = run_dir / "run.log"
    if not log.exists():
        return None
    text = log.read_text()

    calls = [
        {
            "model": m.group(1),
            "req": float(m.group(2)),
            "in_tok": int(m.group(3)),
            "out_tok": int(m.group(4)),
        }
        for m in TIMING.finditer(text)
    ]

    stamps = TS.findall(text)
    wall = _t(stamps[-1]) - _t(stamps[0]) if len(stamps) >= 2 else 0.0

    llm = sum(c["req"] for c in calls)
    it = sum(c["in_tok"] for c in calls)
    ot = sum(c["out_tok"] for c in calls)
    other = max(wall - llm, 0.0)
    return {
        "run": run_dir.name,
        "competition": run_dir.name.rsplit("_", 1)[0],
        "agent": "mlagentbench",
        "llm_calls": len(calls),
        "llm_total_s": round(llm, 2),
        "exec_other_s": round(other, 2),
        "wall_s": round(wall, 2),
        "llm_pct": round(100 * llm / wall, 1) if wall else 0,
        "in_tok": it,
        "out_tok": ot,
        "decode_tput": round(ot / llm, 1) if llm else 0,
    }


def report(s: dict) -> None:
    print(f"\n=== {s['run']} ===")
    print(f"  LLM calls     : {s['llm_calls']}")
    print(f"  LLM total     : {s['llm_total_s']:9.2f}s  ({s['llm_pct']}%)")
    print(f"  exec + other  : {s['exec_other_s']:9.2f}s  "
          f"({round(100 - s['llm_pct'], 1)}%)  (tool/script run + overhead)")
    print(f"  wall-clock    : {s['wall_s']:9.2f}s")
    print(f"  tokens        : {s['in_tok']} in / {s['out_tok']} out")
    print(f"  decode tput   : {s['decode_tput']} out-tok/s (over LLM time)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--summary-csv", type=Path, help="append one row per run")
    args = ap.parse_args()

    run_dirs = (
        [args.run_dir]
        if (args.run_dir / "run.log").exists()
        else sorted(p.parent for p in args.run_dir.glob("*/run.log"))
    )

    rows = []
    for rd in run_dirs:
        s = profile(rd)
        if s:
            report(s)
            rows.append(s)

    if args.summary_csv and rows:
        new = not args.summary_csv.exists()
        with args.summary_csv.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"\nAppended {len(rows)} run(s) to {args.summary_csv}")


if __name__ == "__main__":
    main()
