"""Smoke test for nitpick + quickcheck."""
from runner import call_quickcheck, call_nitpick, check_counterexample, shutdown_server

tests = [
    ("1 + 1 = (2::nat)",       False),  # true; expect no counterexample
    ("rev (rev xs) = xs",      False),  # true
    ("2 + 2 = (5::nat)",       True),   # false; expect a counterexample
    ("xs @ ys = ys @ (xs::nat list)", True),  # false in general; quickcheck or nitpick should find a witness
]

try:
    for goal, should_have_cex in tests:
        print(f"\n--- goal: {goal}")
        r = check_counterexample(goal)
        tag = "PASS" if r["has_counterexample"] == should_have_cex else "MISMATCH"
        print(f"  has_counterexample={r['has_counterexample']} expected={should_have_cex} [{tag}] (tool={r['tool']})")
        if r["evidence"]:
            print(f"  evidence: {r['evidence'][:200]}")
finally:
    shutdown_server()
    print("\nDone.")
