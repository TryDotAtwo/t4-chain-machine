# Kaggle T4 Chain v11 report

- Version 11 completed on two Tesla T4 GPUs.
- The fused physical cell is now warp-cooperative: one warp owns one parent,
  giving 16 active warps in the 512-thread CTA.
- Numerical parity remained green on SM75.
- The 17-parent latency microtest measured 852.150 us per cell launch, but used
  only two CTAs and therefore is not a throughput result.

Version 12 adds a 640-parent saturated measurement with one CTA per T4 SM.
