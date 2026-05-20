"""
llm.py — Gemini CLI wrapper for tactic suggestion.

Calls `gemini -p ...` as a subprocess; caches every response by prompt+model
hash so repeated runs cost no tokens.
"""

from __future__ import annotations
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional


CACHE_DIR = Path.home() / ".llm-isabelle-mvp-cache"
CACHE_DIR.mkdir(exist_ok=True)

GEMINI_BIN = os.environ.get("GEMINI_CLI_BIN", "gemini")
DEFAULT_MODEL = os.environ.get("MVP_LLM_MODEL", "gemini-3-flash-preview")


def _cache_path(prompt: str, model: str) -> Path:
    h = hashlib.sha256((model + "\n" + prompt).encode()).hexdigest()[:24]
    return CACHE_DIR / f"{h}.json"


def call_gemini(prompt: str, *, model: str = None,
                use_cache: bool = True, timeout_s: int = 60) -> str:
    """Call Gemini and return response text. Caches by (model, prompt)."""
    model = model or DEFAULT_MODEL
    cache_p = _cache_path(prompt, model)
    if use_cache and cache_p.exists():
        try:
            return json.loads(cache_p.read_text())["response"]
        except Exception:
            pass  # fall through to live call

    try:
        result = subprocess.run(
            [GEMINI_BIN, "-m", model, "-p", prompt],
            capture_output=True, text=True, timeout=timeout_s,
        )
        response = (result.stdout or "").strip()
    except subprocess.TimeoutExpired:
        return ""
    except Exception as e:
        print(f"[llm] error: {e}")
        return ""

    try:
        cache_p.write_text(json.dumps({
            "prompt": prompt, "model": model, "response": response
        }))
    except Exception:
        pass
    return response


_TACTIC_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])?\s*((?:by|using|proof)\b.*)$")


def _parse_tactics(response: str, max_n: int) -> list[str]:
    """Extract proof-method lines from a possibly-noisy Gemini response."""
    tactics: list[str] = []
    seen = set()
    for raw in response.split("\n"):
        line = raw.strip()
        if not line or line.startswith("```") or line.startswith("#"):
            continue
        m = _TACTIC_LINE_RE.match(line)
        if not m:
            continue
        tac = m.group(1).strip()
        # Strip trailing commentary like "(this works because ...)"
        tac = re.split(r"\s+--\s+|\s+#\s+", tac, maxsplit=1)[0].strip()
        if tac and tac not in seen:
            seen.add(tac)
            tactics.append(tac)
        if len(tactics) >= max_n:
            break
    return tactics


def suggest_tactics(goal: str, *, n: int = 5,
                    prev_tactics: Optional[list[str]] = None,
                    model: str = None) -> list[str]:
    """Ask the LLM for up to n proof method suggestions for `goal`."""
    prev_str = ""
    if prev_tactics:
        prev_str = "\nAlready tried (all failed): " + "; ".join(prev_tactics)

    prompt = f"""You are an expert Isabelle/HOL proof assistant.

Goal:
  lemma "{goal}"
{prev_str}

Suggest {n} DISTINCT proof methods that might discharge this goal. Use compact
Isabelle/HOL syntax. Examples of valid suggestions:
  by simp
  by auto
  by (induct xs) auto
  by (induction xs rule: list.induct) auto
  by (metis add.commute)
  by blast
  by force

Output rules:
- One method per line.
- Each line MUST start with "by", "using", or "proof".
- No commentary, no markdown, no numbering, no explanations.
"""

    # Premise hints from TF-IDF retrieval over HOL library lemmas
    try:
        from premise import select_premises, format_for_prompt
        _premises = select_premises(goal, k=5)
        if _premises:
            prompt = prompt + "\n" + format_for_prompt(_premises) + "\n"
    except Exception:
        pass

    response = call_gemini(prompt, model=model)
    return _parse_tactics(response, n)


if __name__ == "__main__":
    test_goals = [
        "1 + 1 = (2::nat)",
        "rev (rev xs) = xs",
        "(a::int) * 2 = a + a",
        "length (xs @ ys) = length xs + length ys",
    ]
    print(f"Model: {DEFAULT_MODEL}")
    print(f"Cache: {CACHE_DIR}\n")
    for g in test_goals:
        print(f"--- {g}")
        tacs = suggest_tactics(g, n=5)
        if not tacs:
            print("  (no tactics parsed)")
        for t in tacs:
            print(f"  {t}")
        print()
