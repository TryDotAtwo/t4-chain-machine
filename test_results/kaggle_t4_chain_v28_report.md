# Kaggle v28 — final fixed-batch graph sweep

The private notebook completed on two Tesla T4 GPUs. Every fixed-batch CUDA
Graph matched the eager hybrid release exactly (`max_abs = 0`).

| Batch/GPU | Parents/s, 2×T4 | Child scores/s, 2×T4 | Peak bytes/rank |
|---:|---:|---:|---:|
| 1,024 | 124,275 | 2,982,589 | 30,290,944 |
| 2,048 | 196,823 | 4,723,756 | 40,482,304 |
| 4,096 | **200,570** | **4,813,688** | 52,344,320 |
| 8,192 | 197,263 | 4,734,323 | 67,548,672 |

The measured T4 optimum is therefore batch `4096` per GPU for this 48-step
release. Native p002 solve wiring remained replay-valid (`f0`, `-f0`). NCU was
present but hardware counters remained blocked by Kaggle's
`ERR_NVGPUCTRPERM` policy.

The two-step ablation was intentionally inconclusive: all MSE values rounded to
`574.5` in FP16. v29 fixes the disconnected activity gate and runs a longer
FP32 ablation after 300 legal-teacher steps plus staged recovery.
