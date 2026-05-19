"""
repair.py — Staged CEGIS-style proof repair.

When an outline fails verification, escalate through three stages:
  1. local: regenerate one step near the failure
  2. subproof: regenerate the enclosing block
  3. whole: discard and regenerate from scratch with error feedback

After any repair, run Fill to handle any new sorry placeholders introduced.
"""

from __future__ import annotations
from typing import Optional

from llm import call_gemini
from planner import count_sorries, verify_outline, _clean
from fill import fill_outline


_REPAIR_PROMPT = """You are repairing an Isabelle/HOL proof that fails to verify.

Lemma: lemma "{goal}"

Previous proof attempt:
{outline}

Isabelle reported this error:
{error_text}

Instruction: {scope_instr}

Output rules:
- Output ONLY the corrected proof body (everything that comes AFTER `lemma "..."`).
- Do NOT output the lemma declaration. Do NOT use markdown fences. No commentary.
- If you cannot fix a part, replace it with `sorry` so we can try again.
"""

_SCOPE_INSTR = {
    "local": "Modify ONE single step (a single `by ...` line or one `show ... by ...` line) to fix the error. Keep the overall structure intact.",
    "subproof": "Regenerate the enclosing subproof or case branch that contains the error. Keep the outer `proof ... qed` structure.",
    "whole": "Discard the previous attempt and produce a completely new proof. Try a different overall approach (e.g., different induction, case split, or method).",
}


def _llm_repair(goal: str, outline: str, errors: list[str], *,
                scope: str, model: Optional[str] = None) -> str:
    """Ask the LLM to repair the outline at the given scope."""
    error_text = "\n".join(errors[:3]) if errors else "(no specific error)"
    if len(error_text) > 1500:
        error_text = error_text[:1500] + "..."
    prompt = _REPAIR_PROMPT.format(
        goal=goal, outline=outline, error_text=error_text,
        scope_instr=_SCOPE_INSTR[scope],
    )
    response = call_gemini(prompt, model=model)
    return _clean(response) or "sorry"


def repair(goal: str, outline: str, *,
           imports: str = "Main",
           model: Optional[str] = None,
           budget: Optional[dict] = None,
           verbose: bool = True) -> dict:
    """Run staged repair on a failing outline. Returns success/outline/stage/attempts."""
    budget = budget or {"local": 2, "subproof": 2, "whole": 2}
    attempts: list[dict] = []
    current = outline

    # If it already works, nothing to do.
    v = verify_outline(goal, current, imports=imports)
    if v["ok"] and count_sorries(current) == 0:
        return {"success": True, "outline": current, "stage": "none", "attempts": attempts}

    last_errors = v["errors"]

    for stage in ("local", "subproof", "whole"):
        for i in range(budget[stage]):
            if verbose:
                print(f"  [{stage} {i+1}/{budget[stage]}]  errors so far: {len(last_errors)}")

            # Ask LLM for a repair candidate
            candidate = _llm_repair(goal, current, last_errors, scope=stage, model=model)
            attempts.append({"stage": stage, "iter": i, "candidate": candidate})

            # Discharge any sorries the LLM introduced
            if count_sorries(candidate) > 0:
                if verbose:
                    print(f"    candidate has {count_sorries(candidate)} sorry; running Fill")
                fr = fill_outline(goal, candidate, imports=imports, model=model, verbose=False)
                candidate = fr["outline"]

            # Verify the candidate
            v = verify_outline(goal, candidate, imports=imports)
            n_sorry = count_sorries(candidate)
            ok = v["ok"] and n_sorry == 0
            if verbose:
                print(f"    -> verify={v['ok']}, sorries={n_sorry}, {'SOLVED' if ok else 'still broken'}")

            if ok:
                return {
                    "success": True, "outline": candidate, "stage": stage,
                    "attempts": attempts,
                }

            # If the candidate at least verifies (sorries remain), keep it as new baseline
            if v["ok"] and n_sorry <= count_sorries(current):
                current = candidate
            # If verification still fails, update error context but keep current outline
            last_errors = v["errors"] or last_errors

    return {
        "success": False, "outline": current, "stage": "exhausted",
        "attempts": attempts,
    }


if __name__ == "__main__":
    from runner import shutdown_server

    # Deliberately broken outlines to test repair
    test_cases = [
        # Wrong tactic — needs to be changed
        ("length (rev xs) = length xs", "by arith"),

        # Needs induction; bare `by simp` won't crack it
        ("rev (xs @ ys) = rev ys @ rev xs", "by simp"),

        # Inductive proof with wrong tactic in Nil case
        ("rev (xs @ ys) = rev ys @ rev xs", """\
proof (induct xs)
  case Nil
  show ?case by arith
next
  case (Cons x xs)
  then show ?case by simp
qed"""),

        # Should already work — repair should report no work needed
        ("rev (rev xs) = xs", "by simp"),
    ]

    try:
        for goal, outline in test_cases:
            print(f"\n=== {goal} ===")
            print(f"--- starting outline ---")
            print(outline)
            print(f"--- repair ---")
            r = repair(goal, outline)
            tag = "SUCCESS" if r["success"] else "FAILED"
            print(f"  -> {tag} (stage={r['stage']}, attempts={len(r['attempts'])})")
            if r["success"]:
                print(f"  final outline:")
                for line in r["outline"].split("\n"):
                    print(f"    {line}")
    finally:
        shutdown_server()
        print("\nDone.")
