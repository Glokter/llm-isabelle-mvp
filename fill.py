"""
fill.py — Discharge `sorry` placeholders in an Isar outline.

For each sorry in the outline, try a sequence of candidate proof methods
(cheap defaults + LLM-suggested context-aware tactics) until the whole
outline verifies. Repeat until all sorries are gone or we give up.
"""

from __future__ import annotations
import re
from typing import Optional

from llm import call_gemini
from planner import count_sorries, verify_outline


DEFAULT_FILL_TACTICS = ["by simp", "by auto", "by blast", "by force", "by fastforce"]


def _replace_first_sorry(outline: str, replacement: str) -> tuple[str, bool]:
    """Replace the first `sorry` with `replacement`. Returns (new_outline, did_replace)."""
    new = re.sub(r"\bsorry\b", replacement, outline, count=1)
    return new, new != outline


_FILL_PROMPT = """You are completing an Isabelle/HOL proof.

The lemma:
  lemma "{goal}"

Current outline (the placeholder <<FILL_HERE>> marks the subgoal you must discharge):

{marked}

Suggest {n} DISTINCT short proof methods that would prove the subgoal at <<FILL_HERE>>.
The methods may refer to local hypotheses in scope (e.g. inductive hypotheses named
after the case, like `Cons.IH`, or assumptions named `assms`).

Examples of valid suggestions:
  by simp
  by auto
  by (simp add: algebra_simps)
  using Cons by simp
  using Cons.IH by auto
  by (metis some_lemma)

Output rules:
- One method per line.
- Each line MUST start with "by" or "using".
- No commentary, no markdown, no numbering.
"""


_TACTIC_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])?\s*((?:by|using)\b.*)$")


def _parse_tactics(response: str, max_n: int) -> list[str]:
    tactics: list[str] = []
    seen = set()
    for raw in response.split("\n"):
        line = raw.strip()
        if not line or line.startswith("```") or line.startswith("#"):
            continue
        m = _TACTIC_LINE_RE.match(line)
        if not m:
            continue
        tac = re.split(r"\s+--\s+", m.group(1).strip(), maxsplit=1)[0].strip()
        if tac and tac not in seen:
            seen.add(tac)
            tactics.append(tac)
        if len(tactics) >= max_n:
            break
    return tactics


def _context_aware_suggestions(goal: str, outline: str, n: int = 6,
                               model: Optional[str] = None) -> list[str]:
    """Ask the LLM for tactic suggestions for the FIRST sorry in the outline."""
    marked, _ = _replace_first_sorry(outline, "<<FILL_HERE>>")
    prompt = _FILL_PROMPT.format(goal=goal, marked=marked, n=n)
    response = call_gemini(prompt, model=model)
    return _parse_tactics(response, n)


def fill_outline(goal: str, outline: str, *,
                 imports: str = "Main",
                 model: Optional[str] = None,
                 max_iters: int = 8,
                 verbose: bool = True) -> dict:
    """Attempt to discharge all sorries in `outline`. Each iteration fills one
    sorry. Returns dict with success, outline, iterations, attempts."""
    current = outline
    iterations = 0
    all_attempts = []

    while count_sorries(current) > 0 and iterations < max_iters:
        iterations += 1
        n_left = count_sorries(current)
        if verbose:
            print(f"  [iter {iterations}] sorries remaining: {n_left}")

        # Build candidate list: defaults first, then LLM context-aware
        candidates = list(DEFAULT_FILL_TACTICS)
        llm_cands = _context_aware_suggestions(goal, current, n=6, model=model)
        for c in llm_cands:
            if c not in candidates:
                candidates.append(c)

        filled = False
        for cand in candidates:
            trial, replaced = _replace_first_sorry(current, cand)
            if not replaced:
                continue
            r = verify_outline(goal, trial, imports=imports)
            attempt = {"iter": iterations, "candidate": cand, "ok": r["ok"]}
            all_attempts.append(attempt)
            if verbose:
                print(f"    try: {cand}  ->  {'OK' if r['ok'] else 'fail'}")
            if r["ok"]:
                current = trial
                filled = True
                break

        if not filled:
            return {
                "success": False,
                "outline": current,
                "iterations": iterations,
                "remaining_sorries": count_sorries(current),
                "attempts": all_attempts,
            }

    return {
        "success": count_sorries(current) == 0,
        "outline": current,
        "iterations": iterations,
        "remaining_sorries": count_sorries(current),
        "attempts": all_attempts,
    }


if __name__ == "__main__":
    from runner import shutdown_server

    test_cases = [
        # Bare sorry — should be filled by simp
        ("rev (rev xs) = xs", "sorry"),
        ("length (xs @ ys) = length xs + length ys", "sorry"),
        # Inductive outline with sorry in the Cons case
        ("rev (xs @ ys) = rev ys @ rev xs", """\
proof (induct xs)
  case Nil
  show ?case by simp
next
  case (Cons x xs)
  then show ?case sorry
qed"""),
        # Two sorries: both should be filled
        ("map f (xs @ ys) = map f xs @ map f ys", """\
proof (induct xs)
  case Nil
  show ?case sorry
next
  case (Cons x xs)
  then show ?case sorry
qed"""),
    ]

    try:
        for goal, outline in test_cases:
            print(f"\n=== {goal} ===")
            print(f"--- initial outline ({count_sorries(outline)} sorry) ---")
            print(outline)
            print(f"--- filling ---")
            r = fill_outline(goal, outline)
            tag = "SUCCESS" if r["success"] else "FAILED"
            print(f"  -> {tag} (iters={r['iterations']}, attempts={len(r['attempts'])})")
            if r["success"]:
                print(f"  final outline:")
                for line in r["outline"].split("\n"):
                    print(f"    {line}")
            else:
                print(f"  remaining sorries: {r['remaining_sorries']}")
    finally:
        shutdown_server()
        print("\nDone.")
