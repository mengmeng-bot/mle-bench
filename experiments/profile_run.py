"""Profile where wall-clock time goes in an AIDE run.

Non-invasive: parses the timestamps AIDE already writes to logs/aide.log and
joins them with per-node exec_time / metric from logs/journal.json. Produces a
per-step breakdown of the agent loop into:

  - codegen : LLM inference that drafts/improves/debugs the solution code
  - exec    : running the generated code (model training, etc.)
  - feedback: LLM inference that reviews the execution output

Use it to build a baseline of the LLM-inference vs code-execution split, i.e.
to see how much of the run a faster/compressed model would actually save.

Usage:
    python experiments/profile_run.py <run_dir> [--csv out.csv]

where <run_dir> is e.g.
    runs/<run-group>/<competition>_<uuid>/
(the directory that contains run.log and a logs/ subfolder), or a run-group
directory (all child runs are profiled).
"""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

TS = re.compile(
    r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\] INFO: (.*)$"
)
RE_CREATE = re.compile(r"(?:Drafted new node|create new node) ([0-9a-f]{32})")
RE_PARSE_FOR = re.compile(r"parsing execution results for node ([0-9a-f]{32})")
# Tier-2 line injected by agents/aide/patch_backend_timing.py
RE_TIMING = re.compile(
    r"\[llm-timing\].*req_time=([\d.]+) in_tok=(\d+) out_tok=(\d+)"
)


def _t(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f").timestamp()


def parse_aide_log(path: Path) -> list[dict]:
    """Walk aide.log, segmenting each node's lifecycle by marker lines."""
    steps: list[dict] = []
    cur: dict | None = None
    for line in path.read_text().splitlines():
        m = TS.match(line)
        if not m:
            continue
        t, msg = _t(m.group(1)), m.group(2)

        if msg.startswith("Agent is generating code"):
            cur = {"gen_start": t}
            steps.append(cur)
        elif cur is not None and (cm := RE_CREATE.search(msg)):
            cur["node_id"] = cm.group(1)
            cur["gen_end"] = t
        elif cur is not None and msg.startswith("REPL is executing code"):
            cur["exec_start"] = t
        elif cur is not None and (pm := RE_PARSE_FOR.search(msg)):
            cur["exec_end"] = t  # parsing starts == execution finished
            cur.setdefault("node_id", pm.group(1))
        elif cur is not None and (tm := RE_TIMING.search(msg)):
            # phase = feedback once execution finished, else codegen
            phase = "feedback" if "exec_end" in cur else "codegen"
            cur[f"{phase}_req"] = float(tm.group(1))
            cur[f"{phase}_in_tok"] = int(tm.group(2))
            cur[f"{phase}_out_tok"] = int(tm.group(3))
        elif cur is not None and msg.startswith("Parsed results:"):
            cur["feedback_end"] = t
            cur = None  # node lifecycle complete
    return steps


def load_journal(path: Path) -> dict[str, dict]:
    nodes = json.loads(path.read_text())["nodes"]
    return {n["id"]: n for n in nodes}


def profile(run_dir: Path) -> list[dict]:
    aide_log = run_dir / "logs" / "aide.log"
    journal = run_dir / "logs" / "journal.json"
    if not aide_log.exists():
        return []
    jr = load_journal(journal) if journal.exists() else {}

    rows = []
    for s in parse_aide_log(aide_log):
        nid = s.get("node_id", "")
        codegen = s.get("gen_end", 0) - s.get("gen_start", 0)
        # log-derived execution wall time (includes REPL session overhead)
        exec_wall = s.get("exec_end", 0) - s.get("exec_start", 0)
        feedback = s.get("feedback_end", 0) - s.get("exec_end", 0)
        node = jr.get(nid, {})
        # Tier-2 token totals for this step (codegen + feedback calls)
        in_tok = s.get("codegen_in_tok", 0) + s.get("feedback_in_tok", 0)
        out_tok = s.get("codegen_out_tok", 0) + s.get("feedback_out_tok", 0)
        llm_req = s.get("codegen_req", 0) + s.get("feedback_req", 0)
        rows.append(
            {
                "step": node.get("step", ""),
                "node": nid[:8],
                "codegen_s": round(codegen, 2),
                "exec_s": round(node.get("exec_time", exec_wall), 2),
                "exec_wall_s": round(exec_wall, 2),
                "feedback_s": round(feedback, 2),
                "in_tok": in_tok,
                "out_tok": out_tok,
                "tok_per_s": round(out_tok / llm_req, 1) if llm_req else 0,
                "metric": (node.get("metric") or {}).get("value", ""),
                "buggy": node.get("is_buggy", ""),
            }
        )
    return rows


def summarize(run_dir: Path, rows: list[dict]) -> dict:
    """One aggregate row per run (sums, not means)."""
    cg = sum(r["codegen_s"] for r in rows)
    fb = sum(r["feedback_s"] for r in rows)
    ex = sum(r["exec_s"] for r in rows)
    llm = cg + fb
    tot = llm + ex
    it = sum(r["in_tok"] for r in rows)
    ot = sum(r["out_tok"] for r in rows)
    metrics = [
        r["metric"] for r in rows if isinstance(r["metric"], (int, float))
    ]
    return {
        "run": run_dir.name,
        "competition": run_dir.name.rsplit("_", 1)[0],
        "steps": len(rows),
        "codegen_s": round(cg, 2),
        "feedback_s": round(fb, 2),
        "llm_total_s": round(llm, 2),
        "exec_s": round(ex, 2),
        "measured_total_s": round(tot, 2),
        "llm_pct": round(100 * llm / tot, 1) if tot else 0,
        "in_tok": it,
        "out_tok": ot,
        "decode_tput": round(ot / llm, 1) if llm else 0,
        "best_metric": max(metrics) if metrics else "",
    }


def report(run_dir: Path, rows: list[dict]) -> None:
    print(f"\n=== {run_dir} ===")
    if not rows:
        print("  (no aide.log found)")
        return
    has_tok = any(r["out_tok"] for r in rows)  # Tier-2 data present?
    hdr = ["step", "node", "codegen_s", "exec_s", "feedback_s"]
    if has_tok:
        hdr += ["in_tok", "out_tok", "tok_per_s"]
    hdr += ["metric", "buggy"]
    w = {h: max(len(h), *(len(str(r[h])) for r in rows)) for h in hdr}
    print("  " + "  ".join(h.rjust(w[h]) for h in hdr))
    for r in rows:
        print("  " + "  ".join(str(r[h]).rjust(w[h]) for h in hdr))

    s = summarize(run_dir, rows)
    tot = s["measured_total_s"]
    print(f"\n  codegen (LLM) : {s['codegen_s']:8.2f}s")
    print(f"  feedback (LLM): {s['feedback_s']:8.2f}s")
    ex_pct = 100 - s["llm_pct"]
    print(f"  LLM total     : {s['llm_total_s']:8.2f}s ({s['llm_pct']:.1f}%)")
    print(f"  exec (code)   : {s['exec_s']:8.2f}s ({ex_pct:.1f}%)")
    print(f"  measured total: {tot:8.2f}s   ({s['steps']} steps)")
    if has_tok:
        print(f"  tokens        : {s['in_tok']} in / {s['out_tok']} out")
        print(f"  decode tput   : {s['decode_tput']:8.1f} out-tok/s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument(
        "--csv", type=Path, help="write a combined per-step CSV here"
    )
    ap.add_argument(
        "--summary-csv",
        type=Path,
        help="append one aggregate row per run (good for a spreadsheet)",
    )
    args = ap.parse_args()

    # accept either a single run dir or a run-group dir
    run_dirs = (
        [args.run_dir]
        if (args.run_dir / "logs").exists()
        else sorted(p.parent for p in args.run_dir.glob("*/logs"))
    )

    all_rows, summaries = [], []
    for rd in run_dirs:
        rows = profile(rd)
        report(rd, rows)
        if rows:
            summaries.append(summarize(rd, rows))
        for r in rows:
            all_rows.append({"run": rd.name, **r})

    if args.csv and all_rows:
        with args.csv.open("w", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            wcsv.writeheader()
            wcsv.writerows(all_rows)
        print(f"\nWrote {len(all_rows)} per-step rows to {args.csv}")

    if args.summary_csv and summaries:
        new_file = not args.summary_csv.exists()
        with args.summary_csv.open("a", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            if new_file:
                wcsv.writeheader()
            wcsv.writerows(summaries)
        print(f"Appended {len(summaries)} run(s) to {args.summary_csv}")


if __name__ == "__main__":
    main()
