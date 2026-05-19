"""Dump every response field for a deliberately-failing lemma so we
can see how isabelle_client reports proof failures."""

from runner import check_theory, shutdown_server

r = check_theory('lemma broken: "2 + 2 = (5::nat)" by simp')

print("=" * 60)
print(f"ok: {r['ok']}")
print(f"errors collected: {r['errors']}")
print(f"raw response count: {len(r['raw'])}")
print("=" * 60)

for i, resp in enumerate(r["raw"]):
    print(f"\n--- response [{i}] : {type(resp).__name__} ---")
    rt = getattr(resp, "response_type", None)
    if rt is not None:
        print(f"  response_type = {rt!r}")

    body = getattr(resp, "response_body", None)
    if body is None:
        continue

    print(f"  response_body type = {type(body).__name__}")
    for attr in dir(body):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(body, attr)
        except Exception:
            continue
        if callable(val):
            continue
        s = repr(val)
        if len(s) > 220:
            s = s[:220] + "..."
        print(f"    {attr} = {s}")

shutdown_server()
print("\nDone.")
