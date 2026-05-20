"""Verify Complex_Main covers basic real/transcendental functions."""
from runner import check_theory, shutdown_server

tests = [
    ('lemma "(1::real) + 1 = 2" by simp', True),
    ('lemma "sin 0 = (0::real)" by simp', True),
    ('lemma "ln (1::real) = 0" by simp', True),
    ('lemma "(2::real)^3 = 8" by simp', True),
    ('lemma "exp 0 = (1::real)" by simp', True),
]

try:
    for body, expected in tests:
        print(f"\n--- {body}")
        r = check_theory(body, imports="Complex_Main")
        tag = "PASS" if r["ok"] == expected else "MISMATCH"
        print(f"  ok={r['ok']} expected={expected} [{tag}]")
        if r["errors"]:
            print(f"  ERR: {r['errors'][0][:150]}")
finally:
    shutdown_server()
    print("\nDone.")
