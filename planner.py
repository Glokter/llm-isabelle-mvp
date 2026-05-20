"""
planner.py — Isar-style proof outline generator.
"""

from __future__ import annotations
import re
from typing import Optional

from llm import call_gemini


_OUTLINE_PROMPT = """You are an expert Isabelle/HOL theorem prover.

Produce a structured Isar proof for this lemma:
  lemma "{goal}"

Rules:
- ALWAYS output a non-empty proof body.
- Use `proof ... qed` style for non-trivial goals; a single `by ...` line is fine for simple goals.
- For inductive proofs use `proof (induct ...)` or `proof (induction ...)` with `case` branches.
- If you cannot fill a sub-proof, write `sorry` as a placeholder. We will discharge sorries later.
- Output ONLY the proof body — everything that comes AFTER `lemma "..."`.
- Do NOT output the lemma declaration. Do NOT use markdown fences. Do NOT add commentary.

Examples (use as style references, not literal copies):

Goal: lemma "(2::nat) + 3 = 5"
Output:
by simp

Goal: lemma "x \\<in> A \\<Longrightarrow> x \\<in> A \\<union> B"
Output:
by blast

Goal: lemma "card (insert x A) = (if x \\<in> A then card A else card A + 1)"
Output:
proof (cases "x \\<in> A")
  case True
  then show ?thesis by (simp add: insert_absorb)
next
  case False
  then show ?thesis sorry
qed

Now produce the proof body for: lemma "{goal}"
"""


def _clean(text: str) -> str:
    """Strip markdown fences, preamble labels, and trailing blanks."""
    lines = []
    in_fence = False
    for raw in text.split("\n"):
        s = raw.rstrip()
        stripped = s.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            lines.append(s)
            continue
        if stripped.lower() in (
            "output:", "proof:", "here is the proof:", "here is the outline:",
        ):
            continue
        lines.append(s)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def generate_outline(goal: str, *, model: Optional[str] = None, use_rag: bool = True) -> str:
    """Generate an Isar outline (proof body only) for the given goal.
    If the LLM returns nothing usable, fall back to `sorry` so Fill can take over.

    use_rag: retrieve similar exemplars from rag.py and inject them as additional
             few-shot context for the LLM."""
    rag_block = ""
    if use_rag:
        try:
            from rag import retrieve, format_few_shot
            hits = retrieve(goal, k=3)
            if hits:
                rag_block = (
                    "\n\nRetrieved similar exemplars (use as structure reference):\n"
                    + format_few_shot(hits)
                    + "\n"
                )
        except Exception:
            pass  # RAG failure must never break the planner

    premise_block = ""
    try:
        from premise import select_premises, format_for_prompt
        premises = select_premises(goal, k=5)
        if premises:
            premise_block = "\n\n" + format_for_prompt(premises) + "\n"
    except Exception:
        pass
    prompt = _OUTLINE_PROMPT.format(goal=goal) + rag_block + premise_block
    response = call_gemini(prompt, model=model)
    cleaned = _clean(response)
    return cleaned if cleaned else "sorry"


def count_sorries(outline: str) -> int:
    return len(re.findall(r"\bsorry\b", outline))


def verify_outline(goal: str, outline: str, *, imports: str = "Main") -> dict:
    """Run `lemma "GOAL" <outline>` through Isabelle."""
    from runner import check_theory
    body = f'lemma "{goal}"\n{outline}'
    return check_theory(body, imports=imports)


if __name__ == "__main__":
    from runner import shutdown_server

    goals = [
        "1 + 1 = (2::nat)",
        "rev (rev xs) = xs",
        "length (xs @ ys) = length xs + length ys",
        "rev (map f xs) = map f (rev xs)",
        "rev (xs @ ys) = rev ys @ rev xs",
    ]

    try:
        for g in goals:
            print(f"\n=== {g} ===")
            outline = generate_outline(g)
            n_sorry = count_sorries(outline)
            print(f"--- outline ({n_sorry} sorry) ---")
            print(outline)
            print("--- verify ---")
            r = verify_outline(g, outline)
            if r["ok"]:
                tag = "VERIFIED" if n_sorry == 0 else "VERIFIED-WITH-SORRY"
                print(f"  {tag}")
            else:
                print(f"  FAILED")
                for e in r["errors"][:2]:
                    print(f"    ERR: {e[:200]}")
    finally:
        shutdown_server()
        print("\nDone.")
