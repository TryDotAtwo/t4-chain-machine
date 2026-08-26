# Kaggle T4 Chain v21 report

- Private kernel version 21 completed on two Tesla T4 GPUs.
- Causal logits/softmax are computed once per parent/head/query and reused by
  all 32 value dimensions; two MXFP4 N-tiles issue through eight warps.
- Exact physical-cell and persistent route contracts remained green.
- Single-T4 cell throughput improved from v20's 3.427M to 5.125M parents/s.
- Single-T4 24-step chain throughput: 299,415.6 parents/s.
- Full 2xT4 throughput was 2.881M child scores/s because the release-loaded
  outer/middle model still retained FP32 parameters. Version 22 removes that
  mixed-dtype unfused RMSNorm path.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v21/`.
