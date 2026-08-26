# Kaggle v27 — graph-safe full hybrid inference

- Hardware: 2× Tesla T4, batch `2048` per rank, 48 persistent steps.
- Complete tokenizer→outer→middle→native core→head CUDA Graph:
  `167,565 parents/s`, `4,021,551 child scores/s`.
- Peak allocated memory fell to `23,344,128` bytes per rank.
- Persistent core replay remained exact. Native/reference core error: mean
  `0.00401057`, max `0.0625`.
- Real p002 wiring smoke: scramble `f0`, solution `-f0`, CPU/GPU replay valid,
  one expanded parent.
- Legal frozen-teacher 2×T4 training and nested 48→24-call recovery completed.

The final structural ablation cell failed only because the notebook had not put
the repository root on `sys.path`; v28 fixes that import and sweeps larger fixed
graph batches.
