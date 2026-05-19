"""
benchmark.py — Run our system + baselines on a goals file. Output JSON + summary.

Baselines:
  - defaults : try fixed cheap tactics only
  - sledge   : just Sledgehammer, no LLM
Our system:
  - ours     : planner -> fill -> repair (full LLM pipeline)
"""

from __future__ import annotations
import argparse
import json
import re
import time
from pathlib import Path
from typing import Optional

from runner import try_proof, call_sledgehammer, shutdown_server
from solve import solve


DEFAULT_TACTICS = ["by simp", "by auto", "by blast", "by force", "by fastforce"]


def baseline_defaults(goal: str, *, imports: str = "Main") -> dict:
    start = time.time()
    for tac in DEFAULT_TACTICS:
        r = try_proof(goal, tac, imports=imports)
        if r["ok"]:
            return {"success": True, "proof": tac, "time_s": time.time() - start}
    return {"success": False, "proof": None, "time_s": time.time() - start}


def baseline_sledge(goal: str, *, imports: str = "Main") -> dict:
    start = time.time()
    proof = call_sledgehammer(goal, imports=imports)
    if proof is None:
        return {"success": False, "proof": None, "time_s": time.time() - start}
    r = try_proof(goal, proof, imports=imports)
    return {
        "success": r["ok"], "proof": proof if r["ok"] else None,
        "time_s": time.time() - start,
    }


def read_goals(path: str) -> list[str]:
    goals = []
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r'lemma\s+"(.+)"', line)
            if m:
                goals.append(m.group(1))
            else:
                goals.append(line.strip('"'))
    return goals


def run_benchmark(goals_file: str, *,
                  n_goals: Optional[int] = None,
                  imports: str = "Main",
                  model: Optional[str] = None,
                  results_path: Optional[str] = None) -> tuple[list, dict]:
    goals = read_goals(goals_file)
    if n_goals:
        goals = goals[:n_goals]

    results = []
    for i, goal in enumerate(goals, 1):
        short = goal if len(goal) < 70 else goal[:67] + "..."
        print(f"\n[{i}/{len(goals)}] {short}")

        b_def = baseline_defaults(goal, imports=imports)
        b_sl = baseline_sledge(goal, imports=imports)
        ours = solve(goal, imports=imports, model=model, verbose=False)

        results.append({"goal": goal, "defaults": b_def, "sledge": b_sl, "ours": ours})

        d = "OK" if b_def["success"] else "--"
        s = "OK" if b_sl["success"] else "--"
        o = "OK" if ours["success"] else "--"
        print(f"  defaults={d}  sledge={s}  ours={o}   (ours: {ours['time_s']:.1f}s)")

    if results_path:
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)
        Path(results_path).write_text(json.dumps(results, indent=2, default=str))

    n = len(results)
    summary = {
        "n_goals": n,
        "defaults": sum(1 for r in results if r["defaults"]["success"]),
        "sledge":   sum(1 for r in results if r["sledge"]["success"]),
        "ours":     sum(1 for r in results if r["ours"]["success"]),
    }
    # Coverage stats: goals solved by ours that the baselines missed
    only_ours = sum(
        1 for r in results
        if r["ours"]["success"] and not r["sledge"]["success"] and not r["defaults"]["success"]
    )
    summary["only_ours"] = only_ours

    print(f"\n{'='*60}")
    print(f"Summary on {n} goals:")
    for k in ("defaults", "sledge", "ours"):
        v = summary[k]
        pct = v * 100.0 / n if n else 0.0
        print(f"  {k:10s}: {v}/{n}  ({pct:.1f}%)")
    print(f"  only ours : {only_ours}/{n}  (solved by us but missed by both baselines)")
    return results, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", help="path to goals file (one goal per line)")
    p.add_argument("--n", type=int, default=10, help="max number of goals")
    p.add_argument("--out", default="results/bench.json")
    args = p.parse_args()

    try:
        run_benchmark(args.file, n_goals=args.n, results_path=args.out)
    finally:
        shutdown_server()
