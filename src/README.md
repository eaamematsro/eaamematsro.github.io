# src — Reusable Package

All importable, unit‑testable code lives here. Nothing in `src/` should depend on a particular experiment.

## Submodules
- `data/` — dataset loaders and preprocessing
- `models/` — architectures and adapters
- `ops/` — linear algebra + probing utilities (HVP, Lanczos, tr(HC))
- `train/` — training loop and experiment runner
- `eval/` — metrics and evaluation helpers
- `utils/` — logging, seeding, checkpointing, config helpers

**Do:** write pure, modular functions/classes.  
**Don’t:** put sweep logic, SLURM code, or one‑off scripts here.
