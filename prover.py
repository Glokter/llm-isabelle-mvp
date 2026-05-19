"""
prover.py — Stepwise prover combining LLM tactics, Sledgehammer, and cheap defaults.

prove(goal) tries each layer in turn, returning the first proof that verifies.
"""

from __future__ import annotations
import time
from typing import Optional

from runner import try_proof, call_sledgehammer
from llm import suggest_tactics


DEFAULT_TACTICS = ["by simp", "by auto", "by blast", "by force"]


def prove(goal: str, *,
          imports: str = "Main",
          n_tactics: int = 5,
          use_llm: bool = True,
          use_sledge: bool = True,
          model: Optional[str] = None,
          verbose: bool = True) -> dict:
    """Try to prove `goal`. Returns a dict with success, proof, source, attempts, time_s."""
    start = time.time()
    attempts: list[dict] = []
    tried: set[str] = set()

    def attempt(tac: str, source: str) -> bool:
        if tac in tried:
            return False
        tried.add(tac)
        r = try_proof(goal, tac, imports=imports)
        attempts.append({"tactic": tac, "source": source, "ok": r["ok"]})
        if verbose:
            print(f"    [{source:11}] {tac}  ->  {'OK' if r['ok'] else 'fail'}")
        return r["ok"]

    def success(proof: str, source: str) -> dict:
        return {
            "success": True, "proof": proof, "source": source,
            "attempts": attempts, "time_s": time.time() - start,
        }

    # Phase 1: cheap defaults
    for tac in DEFAULT_TACTICS:
        if attempt(tac, "default"):
            return success(tac, "default")

    # Phase 2: LLM suggestions (first pass)
    if use_llm:
        for tac in suggest_tactics(goal, n=n_tactics, model=model):
            if attempt(tac, "llm"):
                return success(tac, "llm")

    # Phase 3: Sledgehammer
    if use_sledge:
        sledge_proof = call_sledgehammer(goal, imports=imports)
        if sledge_proof and attempt(sledge_proof, "sledge"):
            return success(sledge_proof, "sledge")

    # Phase 4: LLM retry with knowledge of failed tactics
    if use_llm:
        prev = list(tried)
        for tac in suggest_tactics(goal, n=n_tactics, prev_tactics=prev, model=model):
            if attempt(tac, "llm-retry"):
                return success(tac, "llm-retry")

    return {
        "success": False, "proof": None, "source": None,
        "attempts": attempts, "time_s": time.time() - start,
    }


if __name__ == "__main__":
    from runner import shutdown_server

    goals = [
        "1 + 1 = (2::nat)",
        "rev (rev xs) = xs",
        "length (xs @ ys) = length xs + length ys",
        "(a::int) * 2 = a + a",
        "rev (map f xs) = map f (rev xs)",
        "A \\<union> B = B \\<union> A",
    ]

    try:
        results = []
        for g in goals:
            print(f"\n=== {g} ===")
            r = prove(g)
            tag = "SUCCESS" if r["success"] else "FAILED"
            print(f"  -> {tag} in {r['time_s']:.1f}s ({len(r['attempts'])} attempts)")
            if r["success"]:
                print(f"  proof: {r['proof']} (via {r['source']})")
            results.append({**r, "goal": g})

        # Summary table
        print("\n" + "=" * 70)
        ok_count = sum(1 for r in results if r["success"])
        print(f"Solved: {ok_count}/{len(results)}")
        by_source = {}
        for r in results:
            if r["success"]:
                by_source[r["source"]] = by_source.get(r["source"], 0) + 1
        print("By source:", by_source)
        print(f"Total time: {sum(r['time_s'] for r in results):.1f}s")
    finally:
        shutdown_server()
        print("\nDone.")
