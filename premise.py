"""
premise.py — TF-IDF based premise selection.

Maintains a small curated database of Isabelle/HOL standard library lemmas
(name + descriptive keywords). Given a goal, retrieves the top-k most relevant
lemma names by cosine similarity over TF-IDF vectors.

The selected lemmas are injected into the LLM tactic-suggestion prompt so the
model can write proofs like  `by (metis add.commute foldr_conv_foldl)`.

This is a deliberately minimal version. The architecture allows swapping in a
sentence-transformer dense retriever as future work.
"""
from __future__ import annotations
from functools import lru_cache
from typing import Optional


# Curated Isabelle/HOL standard library lemmas, each with descriptive keywords.
# Drawn from List.thy, Set.thy, Nat.thy, Fun.thy in the HOL distribution.
LEMMA_DB: dict[str, str] = {
    # --- List
    "rev_rev_ident":      "rev rev list double reverse identity involution",
    "rev_append":         "rev reverse append concatenation distributes list",
    "rev_map":            "rev reverse map composition list functor",
    "length_append":      "length append concatenation add nat list size",
    "length_rev":         "length rev reverse list preserves size",
    "length_map":         "length map list preserves size",
    "length_filter_le":   "length filter list inequality bound",
    "map_append":         "map append list functor distributes concatenation",
    "map_map":            "map map composition list functor",
    "map_id":             "map identity list",
    "filter_append":      "filter append predicate list distributes",
    "filter_filter":      "filter filter compose predicate list",
    "set_append":         "set append concatenation union list membership",
    "set_rev":            "set rev reverse list preserves membership",
    "set_map":            "set map image list functor membership",
    "distinct_rev":       "distinct rev reverse list preserves",
    "distinct_append":    "distinct append concatenation list",
    "take_drop":          "take drop list split append",
    "append_assoc":       "append associative list concatenation",
    "append_Nil":         "append empty list neutral concatenation Nil",
    "rev_eq_Nil":         "rev reverse empty Nil list equation",
    "foldr_conv_foldl":   "foldr foldl conversion list fold accumulator commutative monoid",
    "sum_list_rev":       "sum_list rev reverse list preserves",
    # --- Nat
    "add_0_right":        "nat addition zero right identity neutral",
    "add_0":              "nat addition zero left identity neutral",
    "add_Suc_right":      "nat addition Suc successor right",
    "add_commute":        "nat addition commutative swap order",
    "add_assoc":          "nat addition associative regroup",
    "mult_0_right":       "nat multiplication zero right absorbing",
    "mult_0":             "nat multiplication zero left absorbing",
    "mult_Suc":           "nat multiplication Suc successor distribute",
    "mult_commute":       "nat multiplication commutative swap order",
    "mult_assoc":         "nat multiplication associative regroup",
    "diff_diff_left":     "nat subtraction difference regroup",
    "Suc_pred":           "Suc predecessor positive nat",
    # --- Set
    "Un_commute":         "set union commutative swap symmetric difference",
    "Un_assoc":           "set union associative regroup",
    "Int_commute":        "set intersection commutative swap symmetric",
    "Int_assoc":          "set intersection associative regroup",
    "Un_Int_distrib":     "set union intersection distributive lattice",
    "subset_refl":        "set subset reflexive inclusion",
    "subset_trans":       "set subset transitive inclusion",
    "Un_empty":           "set union empty neutral",
    "Int_empty":          "set intersection empty absorbing",
    "card_insert_le":     "set card insert finite bound inequality",
    # --- Logic / Fun
    "not_not":            "logic negation double involution propositional",
    "imp_disj":           "logic implication disjunction equivalence",
    "conj_commute":       "logic conjunction commutative swap propositional",
    "disj_commute":       "logic disjunction commutative swap propositional",
    "id_apply":           "function identity application",
    "comp_apply":         "function composition application",
}


@lru_cache(maxsize=1)
def _build_index():
    """Lazily build the TF-IDF index. Cached for life of process."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return None
    names = list(LEMMA_DB.keys())
    docs = [name + " " + kws for name, kws in LEMMA_DB.items()]
    vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"\w+")
    matrix = vectorizer.fit_transform(docs)
    return (names, vectorizer, matrix)


def _tokens(s: str) -> set[str]:
    import re
    return set(t.lower() for t in re.findall(r"\w+", s) if len(t) > 1)


def _keyword_fallback(goal: str, k: int) -> list[tuple[str, float]]:
    """Pure keyword overlap, used if sklearn isn't available."""
    goal_t = _tokens(goal)
    scored = []
    for name, kws in LEMMA_DB.items():
        kw_t = _tokens(name) | _tokens(kws)
        overlap = len(goal_t & kw_t)
        if overlap > 0:
            scored.append((overlap / max(len(goal_t | kw_t), 1), name))
    scored.sort(reverse=True)
    return [(name, score) for score, name in scored[:k]]


def select_premises(goal: str, k: int = 5,
                    min_score: float = 0.0) -> list[tuple[str, float]]:
    """Return [(lemma_name, score), ...] — top-k most relevant lemmas for the goal."""
    index = _build_index()
    if index is None:
        return _keyword_fallback(goal, k)

    names, vectorizer, matrix = index
    from sklearn.metrics.pairwise import cosine_similarity
    goal_vec = vectorizer.transform([goal])
    sims = cosine_similarity(goal_vec, matrix)[0]
    order = sims.argsort()[::-1]
    out = []
    for idx in order[:k]:
        if sims[idx] > min_score:
            out.append((names[int(idx)], float(sims[int(idx)])))
    return out


def format_for_prompt(premises: list[tuple[str, float]]) -> str:
    """Format the selected premises for injection into an LLM prompt."""
    if not premises:
        return ""
    lines = ["Potentially relevant Isabelle/HOL library lemmas (consider using these in `by (metis ...)` or `using ... by ...` clauses):"]
    for name, _ in premises:
        lines.append(f"  - {name}")
    return "\n".join(lines)


if __name__ == "__main__":
    test_goals = [
        "rev (rev xs) = xs",
        "(n::nat) + m = m + n",
        "length (xs @ ys) = length xs + length ys",
        "A \\<union> B = B \\<union> A",
        "foldr (op +) xs 0 = foldl (op +) 0 xs",
        "card (insert x A) \\<le> card A + 1",
    ]
    for g in test_goals:
        print(f"\nGoal: {g}")
        for name, sim in select_premises(g, k=4):
            print(f"  {sim:+.3f}  {name}")
