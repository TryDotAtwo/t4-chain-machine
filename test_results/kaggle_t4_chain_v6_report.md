# Kaggle T4 Chain v6 report

- Kernel: `trydotatwo/t4-chain-machine-2xt4-cube4`, version 6, COMPLETE.
- Hardware: two Tesla T4; full compiled PyTorch FP16 model on both ranks.
- Exact workload: complete tokenizer/stem, 8 outer blocks, 4 middle blocks,
  24 fixed core calls, 24 learned route cell-calls, and 24 child scores.
- Best measured point: batch 2,048 per GPU, 214,791 parents/s and
  5,154,987 child scores/s aggregate.
- Batch 4,096 regressed to 4,928,515 child scores/s, so 2,048 is the stable
  PyTorch optimum in this sweep.
- Effective tensor-peak fraction against the 20,455,936 FLOP/parent model is
  3.38%. Peak allocated PyTorch memory at the winner was only 4,399,616 bytes
  per rank.

Conclusion: capacity and VRAM are not the bottleneck. The full graph consists of
many narrow sequential operations and realizes far less than the analytical
30M target. The next optimization must fuse the recurrent core into a persistent
SM75 path; increasing batch further is not useful.

Raw evidence is retained locally under ignored `test_results/kaggle_t4_chain_v6/`.
