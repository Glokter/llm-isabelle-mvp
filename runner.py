"""
runner.py — Isabelle runner + automation helpers.

Layers:
  1. check_theory(body)      — verify a theory snippet
  2. try_proof(goal, proof)  — verify one lemma with a proof body
  3. call_sledgehammer(goal) — get a 'by ...' suggestion from Sledgehammer
"""

from __future__ import annotations
import re
import tempfile
import textwrap
from pathlib import Path
from typing import Optional

from isabelle_client import get_isabelle_client, start_isabelle_server


_proc = None
_isabelle = None
_session_id = None


def _extract_session_id(responses) -> Optional[str]:
    if isinstance(responses, str):
        return responses
    for r in (responses or []):
        body = getattr(r, "response_body", None)
        if body is not None:
            sid = getattr(body, "session_id", None)
            if sid:
                return sid
    return None


def ensure_server(session: str = "HOL"):
    global _proc, _isabelle, _session_id
    if _isabelle is not None and _session_id is not None:
        return _isabelle, _session_id
    server_info, _proc = start_isabelle_server(
        name="mvp_isabelle", log_file="isabelle_server.log"
    )
    print(server_info.strip())
    _isabelle = get_isabelle_client(server_info)
    responses = _isabelle.session_start(session=session)
    sid = _extract_session_id(responses)
    if not sid:
        raise RuntimeError(f"Could not extract session_id from: {responses!r}")
    _session_id = sid
    print(f"session_id: {sid}")
    return _isabelle, _session_id


def shutdown_server():
    global _isabelle, _proc
    try:
        if _isabelle is not None:
            _isabelle.shutdown()
    except Exception:
        pass
    try:
        if _proc is not None:
            _proc.terminate()
            _proc.wait(timeout=3)
    except Exception:
        pass


def _parse_responses(responses):
    """Returns (ok, errors, messages). Messages come from two places:
       - top-level body.message (some notifications)
       - body.nodes[*].messages (per-node — this is where sledgehammer's
         'Try this:' lines actually appear)."""
    overall_ok = None
    errors: list[str] = []
    messages: list[str] = []

    for r in responses:
        body = getattr(r, "response_body", None)
        if body is None:
            continue

        # Structured errors list (from UseTheoriesResults)
        body_errors = getattr(body, "errors", None)
        if isinstance(body_errors, list):
            for msg in body_errors:
                m = getattr(msg, "message", None) or str(msg)
                errors.append(m)

        # Top-level body message (used by some notifications)
        body_msg = getattr(body, "message", None)
        if isinstance(body_msg, str) and body_msg:
            messages.append(body_msg)

        # Per-node messages: this is where sledgehammer output lives
        nodes = getattr(body, "nodes", None)
        if isinstance(nodes, list):
            for node in nodes:
                node_msgs = getattr(node, "messages", None)
                if isinstance(node_msgs, list):
                    for nm in node_msgs:
                        nm_msg = getattr(nm, "message", None)
                        if isinstance(nm_msg, str) and nm_msg:
                            messages.append(nm_msg)

        body_ok = getattr(body, "ok", None)
        if isinstance(body_ok, bool):
            overall_ok = body_ok

    if overall_ok is not None:
        return overall_ok, errors, messages
    return (not errors), errors, messages


def _run_theory(theory_body: str, *, imports: str = "Main"):
    isabelle, sid = ensure_server()
    theory_name = "Scratch"
    full = textwrap.dedent(f"""\
        theory {theory_name}
          imports {imports}
        begin

        {theory_body}

        end
        """)

    with tempfile.TemporaryDirectory() as tmp:
        thy_path = Path(tmp) / f"{theory_name}.thy"
        thy_path.write_text(full)
        responses = list(isabelle.use_theories(
            theories=[theory_name],
            session_id=sid,
            master_dir=str(tmp),
        ))
    ok, errors, messages = _parse_responses(responses)
    return ok, errors, messages, responses


def check_theory(theory_body: str, *, imports: str = "Main", timeout_s: int = 30) -> dict:
    ok, errors, messages, raw = _run_theory(theory_body, imports=imports)
    return {"ok": ok, "errors": errors, "messages": messages, "raw": raw}


def try_proof(goal: str, proof_body: str, *, imports: str = "Main", timeout_s: int = 30) -> dict:
    body = f'lemma "{goal}"\n  {proof_body}'
    return check_theory(body, imports=imports, timeout_s=timeout_s)


_TRY_THIS_RE = re.compile(
    r"Try this:\s+(.+?)(?:\s*\(\d+(?:\.\d+)?\s*[a-zA-Z]+\))?(?:\n|$)"
)


def call_sledgehammer(goal: str, *, imports: str = "Main", timeout_s: int = 60) -> Optional[str]:
    """Run sledgehammer on a goal. Returns the first 'by ...' suggestion or None."""
    body = f'lemma "{goal}"\n  sledgehammer\n  oops'
    _ok, _errors, messages, _raw = _run_theory(body, imports=imports)

    for msg in messages:
        if "Try this:" not in msg:
            continue
        m = _TRY_THIS_RE.search(msg)
        if m:
            proof = m.group(1).strip()
            if proof.startswith(("by ", "using ", "proof")):
                return proof
    return None


if __name__ == "__main__":
    goals = [
        "1 + 1 = (2::nat)",
        "rev (rev xs) = xs",
        "length (xs @ ys) = length xs + length ys",
        # A goal that simp probably can't crack but sledge can find via metis:
        "(a::nat) + b = b + a",
    ]

    try:
        print("\n=== call_sledgehammer ===")
        for g in goals:
            print(f"\n  goal: {g}")
            proof = call_sledgehammer(g)
            if proof:
                v = try_proof(g, proof)
                tag = "VERIFIED" if v["ok"] else "SUGGESTED_BUT_FAILED"
                print(f"    sledge -> {proof}  [{tag}]")
            else:
                print(f"    sledge: no suggestion")
    finally:
        shutdown_server()
        print("\nDone.")


# ===================== nitpick & quickcheck =====================
_NITPICK_RE   = re.compile(r"Nitpick found a (counterexample|nonpotentially spurious counterexample)")
_QUICKCHECK_RE = re.compile(r"Quickcheck (?:has )?found a counterexample")


def call_quickcheck(goal: str, *, imports: str = "Main") -> dict:
    """Run quickcheck on a goal. Cheap (~1-5s). Returns:
       {has_counterexample: bool, evidence: str|None, tool: 'quickcheck'}"""
    body = f'lemma "{goal}"\n  quickcheck\n  oops'
    _ok, _errors, messages, _raw = _run_theory(body, imports=imports)
    for msg in messages:
        if _QUICKCHECK_RE.search(msg):
            return {"has_counterexample": True, "evidence": msg[:400], "tool": "quickcheck"}
    return {"has_counterexample": False, "evidence": None, "tool": "quickcheck"}


def call_nitpick(goal: str, *, imports: str = "Main") -> dict:
    """Run nitpick on a goal. Slower (~5-30s) but stronger. Same return shape."""
    body = f'lemma "{goal}"\n  nitpick\n  oops'
    _ok, _errors, messages, _raw = _run_theory(body, imports=imports)
    for msg in messages:
        if _NITPICK_RE.search(msg):
            return {"has_counterexample": True, "evidence": msg[:400], "tool": "nitpick"}
    return {"has_counterexample": False, "evidence": None, "tool": "nitpick"}


def check_counterexample(goal: str, *, imports: str = "Main",
                          use_quickcheck: bool = True,
                          use_nitpick: bool = True) -> dict:
    """Run quickcheck (cheap) first, then nitpick (more expensive). Stop on first
    counterexample. Use this BEFORE attempting a proof to short-circuit false goals."""
    if use_quickcheck:
        r = call_quickcheck(goal, imports=imports)
        if r["has_counterexample"]:
            return r
    if use_nitpick:
        r = call_nitpick(goal, imports=imports)
        if r["has_counterexample"]:
            return r
    return {"has_counterexample": False, "evidence": None, "tool": None}
