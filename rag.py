"""
rag.py — Micro RAG of hand-curated Isar proof patterns.

A tiny corpus of (lemma, proof) exemplars covering common Isabelle/HOL patterns
(induction on lists, induction on nats, case analysis, basic set reasoning).
Given a goal, we retrieve the top-k most similar exemplars by token Jaccard
similarity and inject them as few-shot examples into the planner prompt.

The corpus is drawn from Concrete Semantics (Nipkow & Klein, 2014) and the
Isabelle/HOL Main library standard examples — all human-authored.
"""

from __future__ import annotations
import re
from typing import Iterable


CORPUS: list[dict] = [
    # ---- list induction ----
    {
        "lemma": "rev (rev xs) = xs",
        "proof": (
            "proof (induct xs)\n"
            "  case Nil show ?case by simp\n"
            "next\n"
            "  case (Cons x xs) then show ?case by simp\n"
            "qed"
        ),
        "tags": ["list", "induction", "rev"],
    },
    {
        "lemma": "length (xs @ ys) = length xs + length ys",
        "proof": (
            "proof (induct xs)\n"
            "  case Nil show ?case by simp\n"
            "next\n"
            "  case (Cons x xs) then show ?case by simp\n"
            "qed"
        ),
        "tags": ["list", "induction", "append", "length"],
    },
    {
        "lemma": "map f (xs @ ys) = map f xs @ map f ys",
        "proof": (
            "proof (induct xs)\n"
            "  case Nil show ?case by simp\n"
            "next\n"
            "  case (Cons x xs) then show ?case by simp\n"
            "qed"
        ),
        "tags": ["list", "induction", "map", "append"],
    },
    {
        "lemma": "rev (xs @ ys) = rev ys @ rev xs",
        "proof": (
            "proof (induct xs)\n"
            "  case Nil show ?case by simp\n"
            "next\n"
            "  case (Cons x xs) then show ?case by simp\n"
            "qed"
        ),
        "tags": ["list", "induction", "rev", "append"],
    },
    # ---- nat induction ----
    {
        "lemma": "(n::nat) + 0 = n",
        "proof": "by simp",
        "tags": ["nat", "addition", "trivial"],
    },
    {
        "lemma": "Suc n \\<noteq> 0",
        "proof": "by simp",
        "tags": ["nat", "Suc", "trivial"],
    },
    {
        "lemma": "(n::nat) + m = m + n",
        "proof": (
            "proof (induct n)\n"
            "  case 0 show ?case by simp\n"
            "next\n"
            "  case (Suc n) then show ?case by simp\n"
            "qed"
        ),
        "tags": ["nat", "induction", "commutative", "addition"],
    },
    # ---- case analysis ----
    {
        "lemma": "(if P then x else x) = x",
        "proof": (
            "proof (cases P)\n"
            "  case True then show ?thesis by simp\n"
            "next\n"
            "  case False then show ?thesis by simp\n"
            "qed"
        ),
        "tags": ["cases", "if", "boolean"],
    },
    {
        "lemma": "(xs = []) \\<or> (\\<exists>y ys. xs = y # ys)",
        "proof": (
            "proof (cases xs)\n"
            "  case Nil then show ?thesis by simp\n"
            "next\n"
            "  case (Cons y ys) then show ?thesis by auto\n"
            "qed"
        ),
        "tags": ["cases", "list", "exists"],
    },
    # ---- set reasoning ----
    {
        "lemma": "A \\<union> B = B \\<union> A",
        "proof": "by auto",
        "tags": ["set", "union", "commutative"],
    },
    {
        "lemma": "A \\<inter> (B \\<union> C) = (A \\<inter> B) \\<union> (A \\<inter> C)",
        "proof": "by auto",
        "tags": ["set", "intersection", "union", "distributive"],
    },
    {
        "lemma": "x \\<in> set xs \\<Longrightarrow> x \\<in> set (xs @ ys)",
        "proof": "by auto",
        "tags": ["set", "list", "append", "membership"],
    },
    # ---- direct propositional ----
    {
        "lemma": "(P \\<longrightarrow> Q) \\<longleftrightarrow> (\\<not>P \\<or> Q)",
        "proof": "by blast",
        "tags": ["logic", "implication", "propositional"],
    },
    {
        "lemma": "(\\<not> \\<not> P) \\<longleftrightarrow> P",
        "proof": "by simp",
        "tags": ["logic", "negation"],
    },
    # ---- structured proof with have ----
    {
        "lemma": "length (rev xs) = length xs",
        "proof": (
            "proof (induct xs)\n"
            "  case Nil show ?case by simp\n"
            "next\n"
            "  case (Cons x xs)\n"
            "  have \"length (rev (x # xs)) = length (rev xs @ [x])\" by simp\n"
            "  also have \"... = length (rev xs) + 1\" by simp\n"
            "  also have \"... = length xs + 1\" using Cons by simp\n"
            "  finally show ?case by simp\n"
            "qed"
        ),
        "tags": ["list", "induction", "rev", "length", "structured"],
    },
]


_TOKEN_RE = re.compile(r"\w+")


def _tokens(s: str) -> set[str]:
    return set(t.lower() for t in _TOKEN_RE.findall(s) if len(t) > 1)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def retrieve(goal: str, k: int = 3) -> list[dict]:
    """Return the top-k most similar exemplars from the corpus."""
    goal_toks = _tokens(goal)
    scored = []
    for entry in CORPUS:
        sim = _jaccard(goal_toks, _tokens(entry["lemma"]) | set(entry.get("tags", [])))
        scored.append((sim, entry))
    scored.sort(key=lambda x: -x[0])
    return [e for s, e in scored[:k] if s > 0]


def format_few_shot(examples: Iterable[dict]) -> str:
    """Format retrieved examples for injection into a planner prompt."""
    blocks = []
    for ex in examples:
        blocks.append(f'Goal: lemma "{ex["lemma"]}"\nProof:\n{ex["proof"]}\n')
    return "\n---\n".join(blocks)


if __name__ == "__main__":
    test_goals = [
        "rev (rev (rev xs)) = rev xs",
        "(n::nat) * 0 = 0",
        "card (insert x A) \\<le> card A + 1",
        "P \\<and> Q \\<longrightarrow> Q \\<and> P",
    ]
    for g in test_goals:
        print(f"\n=== goal: {g}")
        hits = retrieve(g, k=2)
        if not hits:
            print("  (no relevant exemplars)")
        for h in hits:
            print(f"  ← {h['lemma']}  tags={h['tags']}")
