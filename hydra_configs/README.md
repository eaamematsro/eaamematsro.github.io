# configs — Experiment Configuration

All experiments are defined as YAML files. Keep them small and composable.

Subfolders:
- `experiment/` — high‑level recipes (phase_transition, overlap_limits, etc.)
- `model/` — resnet18.yaml, bert_base.yaml, rnn.yaml, adapter params
- `data/` — cifar100.yaml, glue.yaml, wikitext2.yaml
- `train/` — lr/bs/epochs, momentum, schedules, weight decay
- `probe/` — which probes to run (lanczos, trHC, per‑example)
- `cluster/` — local/slurm configs (gpus, cpus, time limits)

**Resolved configs** are saved into each `runs/<id>/config_resolved.yaml` for perfect provenance.
