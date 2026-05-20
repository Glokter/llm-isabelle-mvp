"""
prover.py — Stepwise prover with two-layer beam search.

Layer 0: closing methods (`by X`) from defaults + LLM + sledgehammer.
Layer 1: structural step + closer (`apply (induct xs) apply auto done` etc.).
"""

from __future__ import annotations
import re
import time
from typing import Optional

from runner import try_proof, call_sledgehammer
from llm import suggest_tactics, call_gemini
from reranker import rerank


DEFAULT_CLOSERS = ["by simp", "by auto", "by blast", "by force", "by fastforce"]
DEFAULT_APPLY_CLOSERS = ["auto", "simp", "blast", "force", "fastforce", "metis"]


_APPLY_PROMPT = """You are an Isabelle/HOL proof assistant.

Goal:
  lemma "{goal}"

Suggest {n} STRUCTURAL first-step tactics that would make progress on this goal.
A structural step is what you put after `apply (...)`. Examples:
  induct xs
  induction xs
  induct xs rule: list.induct
  cases xs
  cases "x = y"
  rule ccontr
  rule iffI
  intro impI

Output rules:
- One tactic per line. NO `apply` prefix, NO parentheses, NO `by`.
- {n} distinct tactics.
- No commentary, no markdown.
"""


def _suggest_apply_steps(goal: str, *, n: int = 4, model: Optional[str] = None) -> list[str]:
    prompt = _APPLY_PROMPT.format(goal=goal, n=n)
    response = call_gemini(prompt, model=model)
    steps = []
    seen = set()
    for raw in response.split("\n"):
        line = raw.strip()
        if not line or line.startswith(("#", "```")):
            continue
        line = re.sub(r"^[-*0-9.)\s]+", "", line)
        # Strip accidental `apply` prefixes if model adds them
        line = re.sub(r"^apply\s+\(?", "", line).rstrip(")")
        if line and line not in seen:
            seen.add(line)
            steps.append(line)
        if len(steps) >= n:
            break
    return steps


def beam_prove(goal: str, *,
               imports: str = "Main",
               beam_width: int = 4,
               use_llm: bool = True,
               use_sledge: bool = True,
               model: Optional[str] = None,
               verbose: bool = True) -> dict:
    """Two-layer beam search prover."""
    start = time.time()
    attempts: list[dict] = []
    tried: set[str] = set()

    def attempt(proof: str, source: str, layer: int) -> bool:
        if proof in tried:
            return False
        tried.add(proof)
        r = try_proof(goal, proof, imports=imports)
        attempts.append({"proof": proof, "source": source, "layer": layer, "ok": r["ok"]})
        if verbose:
            short = proof if len(proof) < 70 else proof[:67] + "..."
            print(f"    [L{layer} {source:11}] {short}  ->  {'OK' if r['ok'] else 'fail'}")
        return r["ok"]

    def success(proof: str, source: str, layer: int) -> dict:
        return {
            "success": True, "proof": proof, "source": source, "layer": layer,
            "attempts": attempts, "time_s": time.time() - start,
        }

    # ===== Layer 0: closing methods =====
    layer0: list[tuple[str, str]] = [(t, "default") for t in DEFAULT_CLOSERS]
    if use_llm:
        for t in suggest_tactics(goal, n=beam_width, model=model):
            layer0.append((t, "llm"))

    for proof, src in layer0[: beam_width + len(DEFAULT_CLOSERS)]:
        if attempt(proof, src, 0):
            return success(proof, src, 0)

    if use_sledge:
        sp = call_sledgehammer(goal, imports=imports)
        if sp and attempt(sp, "sledge", 0):
            return success(sp, "sledge", 0)

    # ===== Layer 1: structural step + closer =====
    if use_llm:
        apply_steps = _suggest_apply_steps(goal, n=beam_width, model=model)
    else:
        apply_steps = ["induct xs", "cases xs"]

    for step in apply_steps:
        # Try each apply_step combined with each closer
        for closer in DEFAULT_APPLY_CLOSERS:
            # `by (STEP) CLOSER` is the compact form of apply STEP apply CLOSER done
            proof = f"by ({step}) {closer}"
            if attempt(proof, "beam-d1", 1):
                return success(proof, "beam-d1", 1)
        # Also try with explicit apply form (some tactics work this way and not the other)
        proof = f"apply ({step}) apply auto done"
        if attempt(proof, "beam-d1-apply", 1):
            return success(proof, "beam-d1-apply", 1)

    # ===== Layer 2 (light): retry LLM with feedback =====
    if use_llm:
        prev = list(tried)
        retry = suggest_tactics(goal, n=beam_width, prev_tactics=prev, model=model)
        for proof in retry:
            if attempt(proof, "llm-retry", 0):
                return success(proof, "llm-retry", 0)

    return {
        "success": False, "proof": None, "source": None, "layer": None,
        "attempts": attempts, "time_s": time.time() - start,
    }


# Backwards-compatible alias for solve.py / fill.py callers
def prove(goal: str, **kwargs) -> dict:
    return beam_prove(goal, **kwargs)


if __name__ == "__main__":
    from runner import shutdown_server

    goals = [
        "1 + 1 = (2::nat)",                                # L0 trivial
        "rev (rev xs) = xs",                                # L0 simp
        "rev (xs @ ys) = rev ys @ rev xs",                  # L0 or L1 (induct)
        "length (rev xs) = length xs",                      # L0 simp
        # The kind of goal where L1 should earn its keep:
        "map f (rev xs) = rev (map f xs)",                  # may need induct
        # Slightly harder
        "foldr (op +) (xs::nat list) 0 = foldl (op +) 0 xs",
    ]

    try:
        results = []
        for g in goals:
            print(f"\n=== {g} ===")
            r = beam_prove(g)
            tag = "SUCCESS" if r["success"] else "FAILED"
            print(f"  -> {tag} in {r['time_s']:.1f}s (layer={r['layer']}, attempts={len(r['attempts'])})")
            if r["success"]:
                print(f"  proof: {r['proof']}  (via {r['source']})")
            results.append({**r, "goal": g})

        print("\n" + "=" * 70)
        ok = sum(1 for r in results if r["success"])
        by_layer = {}
        for r in results:
            if r["success"]:
                by_layer[r["layer"]] = by_layer.get(r["layer"], 0) + 1
        print(f"Solved: {ok}/{len(results)}")
        print(f"By layer: {by_layer}")
    finally:
        shutdown_server()
        print("\nDone.")
