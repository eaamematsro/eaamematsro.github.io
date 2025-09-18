# src/data — Datasets & Preprocessing

- `dataloaders.py`: builds PyTorch DataLoaders from config.
- Transform utilities (normalization, augmentation) per dataset.
- Optional dataset wrappers for per‑example gradient access.

**Do:** keep data I/O and transforms here.  
**Don’t:** implement training/evaluation logic here.
