# src/ops — Linear Algebra & Probes

Math utilities used across experiments:
- `hvp.py`: Hessian‑vector products
- `lanczos.py`: top‑k eigenpairs / λ_max
- `trhc.py`: estimators for `tr(HC)` (Hutch++ / eigen‑projection)
- `per_example.py`: per‑example grads (functorch/BackPACK helpers)

**Do:** ensure functions are deterministic given seeds.  
**Don’t:** read configs or write to disk here (return numpy/torch objects).
