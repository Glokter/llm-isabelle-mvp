"""Dump every response field from a sledgehammer call so we can see
where its 'Try this:' suggestions actually live."""

import tempfile, textwrap
from pathlib import Path
from runner import ensure_server, shutdown_server

isabelle, sid = ensure_server()

body = textwrap.dedent('''\
    theory Scratch
      imports Main
    begin

    lemma "1 + 1 = (2::nat)"
      sledgehammer
      oops

    end
    ''')

with tempfile.TemporaryDirectory() as tmp:
    thy = Path(tmp) / "Scratch.thy"
    thy.write_text(body)
    responses = list(isabelle.use_theories(
        theories=["Scratch"], session_id=sid, master_dir=str(tmp)
    ))

print(f"\nGot {len(responses)} responses\n")
for i, r in enumerate(responses):
    print(f"--- [{i}] {type(r).__name__} ---")
    rt = getattr(r, "response_type", None)
    if rt:
        print(f"  response_type = {rt!r}")
    body_obj = getattr(r, "response_body", None)
    if body_obj is None:
        print()
        continue
    print(f"  body type = {type(body_obj).__name__}")
    for attr in dir(body_obj):
        if attr.startswith("_") or attr.startswith("model_"):
            continue
        try:
            val = getattr(body_obj, attr)
        except Exception:
            continue
        if callable(val):
            continue
        s = repr(val)
        if len(s) > 500:
            s = s[:500] + "...<truncated>"
        print(f"    {attr} = {s}")
    print()

shutdown_server()
print("Done.")
