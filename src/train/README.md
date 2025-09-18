# src/train — Training & Runner

- `loop.py`: one‑experiment training/eval loop (no CLI).
- `runner.py`: high‑level `run_experiment(cfg)` that wires data → model → train → probes → saves artifacts.

**Do:** take a resolved config dict and return metrics/paths.  
**Don’t:** parse CLI args here.
