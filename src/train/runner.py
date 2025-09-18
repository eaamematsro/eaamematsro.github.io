from pathlib import Path

def run_experiment(cfg: dict):
    """Stub experiment runner.
    Replace with: data, model, train, probes, metrics.
    """

    print(f"Running experiment with config: {cfg}")
    rundir = Path("runs") / "example_run"
    rundir.mkdir(parents=True, exist_ok=True)
    (rundir/"metrics.json").write_text('{"accuracy": 0.95}')
    return rundir