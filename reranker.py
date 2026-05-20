"""
reranker.py — Lightweight ML reranker for tactic candidates.

For each (goal, tactic) pair we extract hand-engineered features (goal shape,
tactic identity, goal-tactic interactions) and learn a logistic-regression model
on (goal, tactic, success) triples mined from benchmark logs.

Training data is bootstrapped from the BENCHMARK output JSONs:
  - if a goal's `defaults.proof` is e.g. `by auto`, then `by simp` (which is
    tried before `by auto`) is a negative for this goal, and `by auto` is a
    positive.
  - if a goal has all defaults fail, all DEFAULT_TACTICS are negatives.

If sklearn or sufficient data are unavailable, falls back to hand-tuned weights.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Optional


DEFAULT_TACTIC_ORDER = [
    "by simp", "by auto", "by blast", "by force", "by fastforce",
]


def extract_features(goal: str, tactic: str) -> dict:
    """Hand-engineered features for one (goal, tactic) pair."""
    g = goal.lower()
    t = tactic.lower()
    feats = {
        # goal shape
        "goal_len": len(goal),
        "goal_has_induct_kw": int(bool(re.search(r"\b(induct|cases?)\b", g))),
        "goal_has_list_op": int(bool(re.search(
            r"\b(rev|map|filter|length|hd|tl|take|drop|set|distinct)\b|@",
            g))),
        "goal_has_nat": int(bool(re.search(r"\bnat\b|::\s*nat\b|\bsuc\b", g))),
        "goal_has_set": int(re.search(r"[\u2208\u222a\u2229\u2286]", goal) is not None
                            or "\\<in>" in g or "\\<union>" in g),
        "goal_has_logic": int(re.search(r"[\u27f9\u27f6\u2227\u2228\u00ac]", goal) is not None
                              or any(s in goal for s in ["\\<longrightarrow>", "\\<and>", "\\<or>"])),
        "goal_has_quant": int(re.search(r"[\u22c0\u2200\u2203]", goal) is not None
                              or "\\<forall>" in g or "\\<exists>" in g),
        "goal_has_arith": int(any(c in goal for c in ["+", "-", "*"])
                              and not any(s in g for s in ["set", "list"])),
        # tactic identity / shape
        "tac_simp": int("simp" in t),
        "tac_auto": int("auto" in t),
        "tac_blast": int("blast" in t),
        "tac_force": int("force" in t and "fast" not in t),
        "tac_fastforce": int("fastforce" in t),
        "tac_metis": int("metis" in t),
        "tac_induct": int("induct" in t),
        "tac_cases": int("cases" in t),
        "tac_starts_by": int(t.startswith("by ")),
        "tac_starts_apply": int(t.startswith("apply") or "apply" in t.split("\n")[0]),
        "tac_complexity": len(tactic.split()),
        # interactions
        "list_x_induct": int(bool(re.search(r"\b(rev|map|filter|@)\b", g)) and "induct" in t),
        "list_x_simp": int(bool(re.search(r"\b(rev|map|filter|@)\b", g)) and "simp" in t),
        "nat_x_simp": int("nat" in g and "simp" in t),
        "set_x_auto": int(re.search(r"[\u2208\u222a\u2229]", goal) is not None and "auto" in t),
        "logic_x_blast": int(re.search(r"[\u27f9\u2227\u2228]", goal) is not None and "blast" in t),
        "induct_x_induct": int(bool(re.search(r"\b(induct|cases?)\b", g)) and "induct" in t),
    }
    return feats


# Hand-tuned fallback weights (used if no training data).
# Domain priors: simp/auto are cheap and often work; metis usually means goal is
# hard; induct goes with list-op goals; etc.
DEFAULT_WEIGHTS: dict[str, float] = {
    "goal_len": -0.001,
    "goal_has_induct_kw": 0.10,
    "goal_has_list_op": 0.05,
    "goal_has_nat": 0.05,
    "goal_has_set": 0.05,
    "goal_has_logic": 0.0,
    "goal_has_quant": -0.05,
    "goal_has_arith": 0.10,

    "tac_simp": 0.80,
    "tac_auto": 0.70,
    "tac_blast": 0.40,
    "tac_force": 0.20,
    "tac_fastforce": 0.30,
    "tac_metis": -0.10,
    "tac_induct": 0.0,
    "tac_cases": 0.0,
    "tac_starts_by": 0.20,
    "tac_starts_apply": -0.10,
    "tac_complexity": -0.03,

    "list_x_induct": 0.60,
    "list_x_simp": 0.30,
    "nat_x_simp": 0.40,
    "set_x_auto": 0.50,
    "logic_x_blast": 0.50,
    "induct_x_induct": 0.80,
}

_FEATURE_KEYS = list(DEFAULT_WEIGHTS.keys())


# Cache of the active weights (loaded from a trained model if present, else defaults)
_WEIGHTS_CACHE: Optional[dict] = None
_WEIGHTS_PATH = Path.home() / "llm-isabelle-mvp" / "reranker_weights.json"


def _load_weights() -> dict:
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is not None:
        return _WEIGHTS_CACHE
    if _WEIGHTS_PATH.exists():
        try:
            _WEIGHTS_CACHE = json.loads(_WEIGHTS_PATH.read_text())
            return _WEIGHTS_CACHE
        except Exception:
            pass
    _WEIGHTS_CACHE = DEFAULT_WEIGHTS
    return _WEIGHTS_CACHE


def score(goal: str, tactic: str, weights: Optional[dict] = None) -> float:
    """Score one (goal, tactic) pair. Higher = more likely to succeed."""
    w = weights if weights is not None else _load_weights()
    feats = extract_features(goal, tactic)
    return sum(w.get(k, 0.0) * v for k, v in feats.items())


def rerank(goal: str, tactics: list[str], weights: Optional[dict] = None) -> list[str]:
    """Stable-sort tactics by predicted success score, highest first."""
    if not tactics:
        return tactics
    decorated = [(score(goal, t, weights), -i, t) for i, t in enumerate(tactics)]
    decorated.sort(reverse=True)
    return [t for _, _, t in decorated]


def _harvest_triples(json_paths: list[str]) -> list[tuple[str, str, int]]:
    """Mine (goal, tactic, success) triples from benchmark JSONs.

    Logic: defaults run [simp, auto, blast, force, fastforce] in order; the
    recorded `proof` is whichever succeeded first, so everything before it is a
    negative example. If defaults failed entirely, all five are negatives.
    """
    triples: list[tuple[str, str, int]] = []
    for jp in json_paths:
        try:
            data = json.loads(Path(jp).read_text())
        except Exception as e:
            print(f"  warn: could not read {jp}: {e}")
            continue
        for entry in data:
            goal = entry.get("goal", "")
            if not goal:
                continue
            d = entry.get("defaults", {}) or {}
            if d.get("skipped"):
                continue  # false-lemma skip — not real failure data
            if d.get("success") and d.get("proof") in DEFAULT_TACTIC_ORDER:
                proof = d["proof"]
                idx = DEFAULT_TACTIC_ORDER.index(proof)
                for fail_tac in DEFAULT_TACTIC_ORDER[:idx]:
                    triples.append((goal, fail_tac, 0))
                triples.append((goal, proof, 1))
            elif not d.get("success"):
                for fail_tac in DEFAULT_TACTIC_ORDER:
                    triples.append((goal, fail_tac, 0))
    return triples


def train(json_paths: list[str], save: bool = True) -> dict:
    """Train logistic regression from benchmark logs; save learned weights."""
    triples = _harvest_triples(json_paths)
    pos = sum(1 for _, _, y in triples if y == 1)
    neg = sum(1 for _, _, y in triples if y == 0)
    print(f"[reranker.train] data: {pos} positive, {neg} negative ({len(triples)} total)")
    if pos < 3 or neg < 3:
        print("[reranker.train] not enough data; keeping default weights")
        return DEFAULT_WEIGHTS
    try:
        from sklearn.linear_model import LogisticRegression
        import numpy as np
        X = np.array([[extract_features(g, t)[k] for k in _FEATURE_KEYS]
                      for g, t, _ in triples], dtype=float)
        y = np.array([lbl for _, _, lbl in triples], dtype=int)
        model = LogisticRegression(max_iter=1000, C=1.0)
        model.fit(X, y)
        learned = dict(zip(_FEATURE_KEYS, model.coef_[0].tolist()))
        print(f"[reranker.train] fit complete. accuracy on training data: "
              f"{model.score(X, y):.3f}")
        if save:
            _WEIGHTS_PATH.write_text(json.dumps(learned, indent=2))
            print(f"[reranker.train] saved weights to {_WEIGHTS_PATH}")
        global _WEIGHTS_CACHE
        _WEIGHTS_CACHE = learned
        return learned
    except ImportError:
        print("[reranker.train] sklearn not available; using defaults")
        return DEFAULT_WEIGHTS


if __name__ == "__main__":
    # Try to train from any benchmark JSONs we've already produced
    results_dir = Path.home() / "llm-isabelle-mvp" / "results"
    if results_dir.exists():
        json_paths = [str(p) for p in results_dir.glob("*.json")]
        print(f"Found {len(json_paths)} benchmark JSON(s) for training.")
        train(json_paths)

    # Sanity check
    cases = [
        ("rev (rev xs) = xs",
         ["by simp", "by (induct xs) simp_all", "by metis", "apply auto done"]),
        ("(n::nat) + m = m + n",
         ["by arith", "by (induct n) auto", "by simp", "by metis"]),
        ("A \\<union> B = B \\<union> A",
         ["by auto", "by (induct A) auto", "by metis", "by simp"]),
    ]
    for goal, tactics in cases:
        print(f"\nGoal: {goal}")
        for t in rerank(goal, tactics):
            print(f"  {score(goal, t):+.3f}  {t}")
