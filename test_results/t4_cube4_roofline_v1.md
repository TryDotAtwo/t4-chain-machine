# T4 Cube4 roofline v1

- Model: 1,017,614 parameters; packed weights 1,872,796 bytes.
- Full model tensor arithmetic: 20,455,936 FLOP/parent with 24 base and 24
  learned route-cell calls; each parent produces 24 move scores.
- Selected CTA: 16 parents, 512 threads / 16 warps, one block per SM.
- Shared layout: 24,576-byte ping-pong state + 34,368-byte staged cell +
  2,048-byte scratch = 60,992 bytes. The 24-parent shape needs 73,280 bytes and
  is rejected.
- Persistent grid per T4: 40 CTAs, 640 parents per microtile.
- Two T4s own independent parent shards. No collective is permitted in the
  inference hot path; compact selected results merge at a boundary.
- Analytical target at 20% of 65 TFLOP/s per GPU: 30.5M child scores/s total.
  Required peak fraction for 30M is 19.67%. This excludes non-tensor search
  overhead and is not an end-to-end measurement.

The next acceptance gate is a complete SM75 persistent evaluator with numerical
parity, followed by an on-Kaggle throughput/occupancy/L2-hit sweep.
