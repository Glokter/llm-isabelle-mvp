"""
solve.py — End-to-end orchestrator.

Pipeline: planner -> fill -> repair.
Returns a uniform result dict so benchmark.py can compare cleanly.
"""

from __future__ import annotations
import time
from typing import Optional

from planner import generate_outline, verify_outline, count_sorries
from fill import fill_outline
from repair import repair


def solve(goal: str, *, imports: str = "Main",
          model: Optional[str] = None, verbose: bool = False) -> dict:
    start = time.time()
    log = []

    # 1. Planner outline
    outline = generate_outline(goal, model=model)
    log.append({"stage": "outline", "n_sorry": count_sorries(outline)})
    if verbose:
        print(f"  outline: {count_sorries(outline)} sorries")

    # 2. Fill sorries (if any)
    if count_sorries(outline) > 0:
        fr = fill_outline(goal, outline, imports=imports, model=model, verbose=False)
        outline = fr["outline"]
        log.append({"stage": "fill", "ok": fr["success"], "remaining": fr["remaining_sorries"]})
        if verbose:
            print(f"  fill: ok={fr['success']}, remaining={fr['remaining_sorries']}")

    # 3. Check current state
    v = verify_outline(goal, outline, imports=imports)
    if v["ok"] and count_sorries(outline) == 0:
        return {
            "success": True, "outline": outline,
            "needed": [l["stage"] for l in log], "log": log,
            "time_s": time.time() - start,
        }

    # 4. Repair
    rep = repair(goal, outline, imports=imports, model=model, verbose=False)
    log.append({"stage": "repair", "ok": rep["success"], "repair_stage": rep["stage"]})
    if verbose:
        print(f"  repair: ok={rep['success']}, stage={rep['stage']}")

    return {
        "success": rep["success"],
        "outline": rep["outline"] if rep["success"] else outline,
        "needed": [l["stage"] for l in log], "log": log,
        "time_s": time.time() - start,
    }


if __name__ == "__main__":
    from runner import shutdown_server

    goals = [
        "1 + 1 = (2::nat)",
        "rev (rev xs) = xs",
        "length (xs @ ys) = length xs + length ys",
        "rev (xs @ ys) = rev ys @ rev xs",
        "map f (xs @ ys) = map f xs @ map f ys",
    ]
    try:
        for g in goals:
            print(f"\n=== {g} ===")
            r = solve(g, verbose=True)
            tag = "SUCCESS" if r["success"] else "FAILED"
            print(f"  -> {tag} in {r['time_s']:.1f}s")
            if r["success"]:
                print(f"  proof: {r['outline'][:120]}{'...' if len(r['outline']) > 120 else ''}")
    finally:
        shutdown_server()
