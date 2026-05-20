"""Small miniF2F test — 5 hard goals with Complex_Main imports."""
from pathlib import Path
from benchmark import run_benchmark
from runner import shutdown_server

try:
    run_benchmark(
        str(Path.home() / "llm-isabelle-mvp" / "datasets" / "mini_f2f" / "mini_f2f_validation.txt"),
        n_goals=5,
        imports="Complex_Main",
        results_path=str(Path.home() / "llm-isabelle-mvp" / "results" / "bench_minif2f5.json"),
    )
finally:
    shutdown_server()
