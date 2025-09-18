# scripts — Thin CLIs

Small entrypoints that read configs and call into `src/`:

- `run.py`: one experiment from a YAML config (+ key=value overrides)
- `sweep.py`: iterate a grid/list of overrides (can call `run.py`)
- `probe.py`: run probes (HVP, tr(HC), eigen) on an existing checkpoint
- `postprocess.py`: aggregate `runs/` into `results/` tables/figures

**No core logic here** — only argument parsing and delegation to `src/`.
