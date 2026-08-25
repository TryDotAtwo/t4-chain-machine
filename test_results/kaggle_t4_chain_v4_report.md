# Kaggle 2xT4 Chain Machine v4

- Kernel: `trydotatwo/t4-chain-machine-2xt4-cube4`, version 4.
- Status: `COMPLETE`.
- Hardware: two Tesla T4 GPUs.
- Native gate on both GPUs: `mxfp4_wmma_ok graph_replay_ok no_global_dequant_buffer`.
- DDP: `world_size=2`, measurement scope `2xcuda`.
- Teacher checkpoint SHA-256:
  `58af301a4f2b77d503b6e12d450589c64c076624d3e1ff291128c23663ad3164`.
- Distillation smoke produced score, listwise, and six-zone anchor losses.
- Packed student: 1,017,614 parameters; 1,869,340 weight bytes plus 3,456 E8M0 scale bytes.
- Reference training-path throughput: 3,390 candidates/s. This is not the native
  inference result and does not pass the 10M candidates/s inference gate.

The validated native kernel covers packed MXFP4 linear WMMA and CUDA Graph replay.
Full fused tokenizer/outer/middle/attention/chain/output inference remains required
before an end-to-end throughput claim.

