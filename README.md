# attention-lab

GPU kernel + distributed collective playground.

## What is implemented

### Part 1 — Fused Softmax Kernel
- CUDA kernel in `kernels/softmax.cu`
- Rust launcher in `src/softmax.rs`
- Feature-gated with `--features cuda` so CPU-only `cargo check` still works
- Numerically stable row-wise softmax: subtract row max, compute `exp(x - max)`, divide by row sum

### Part 2 — Ring AllReduce
- Pure Rust implementation in `src/ring_allreduce.rs`
- N worker threads connected in a ring with `std::sync::mpsc`
- Two phases: scatter-reduce, then allgather

## Why stable softmax?

Softmax looks simple, but the naive form is numerically fragile. If a row contains large logits,
computing `exp(x)` directly can overflow and poison the whole output.

The standard fix is to subtract the row maximum first:

`softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))`

That shift does not change the final probabilities, but it keeps the exponentials in a safe range.

## Softmax reduction strategy

Each CUDA block handles one row.

The kernel uses a two-level reduction pattern twice: once for the row max, once for the row sum.

1. **Warp-level reduction** with `__shfl_down_sync`
   - each warp reduces thread-local partial values through register shuffles
   - this avoids going to shared memory immediately
2. **Block-level reduction** with shared memory
   - each warp writes one partial result to shared memory
   - the first warp reduces those partials to the final block-wide value

The kernel then broadcasts the reduced max and reduced sum to the full block before normalizing the
output row.

## Ring AllReduce algorithm

The collective is implemented in two phases.

### 1) Scatter-reduce
- `N - 1` steps
- each worker sends one chunk to its right neighbor
- each worker receives one chunk from its left neighbor
- the received chunk is **added** into the local buffer

After this phase, each worker holds one fully reduced chunk.

### 2) Allgather
- `N - 1` steps
- workers circulate those fully reduced chunks around the ring
- the received chunk is **overwritten** into the local buffer

After this phase, every worker has the full reduced vector.

## Verification

### Local CPU tests
```bash
cargo test
```

### Remote GPU tests
```bash
cargo test --features cuda
```

Verified on a remote RTX 3090 host: **5 tests passed**.

## Isolated benchmarks

These benchmark modes time the operations themselves inside one already-running process. They do not
measure process startup.

### Ring AllReduce benchmark (local)

Command:

```bash
cargo run --release -- bench-ring
```

Results on M2 Pro:

| world_size | vec_len | iterations | median_us | p95_us | min_us | max_us |
| ---------- | ------- | ---------- | --------- | ------ | ------ | ------ |
| 4 | 1024 | 30 | 110.00 | 177.38 | 88.92 | 182.67 |
| 4 | 16384 | 30 | 206.29 | 267.71 | 151.50 | 295.50 |
| 8 | 16384 | 30 | 356.17 | 433.12 | 304.00 | 456.04 |
| 8 | 262144 | 30 | 1109.83 | 1551.67 | 945.46 | 1766.54 |

### Softmax kernel benchmark (remote GPU)

Command:

```bash
cargo run --release --features cuda -- bench-softmax
```

Results on RTX 3090:

| rows | cols | iterations | median_us | p95_us | min_us | max_us |
| ---- | ---- | ---------- | --------- | ------ | ------ | ------ |
| 128 | 128 | 100 | 6.80 | 7.46 | 6.63 | 13.36 |
| 1024 | 1024 | 100 | 18.77 | 19.53 | 18.08 | 25.87 |
| 4096 | 1024 | 100 | 48.93 | 49.73 | 48.47 | 52.13 |

These GPU timings reuse one CUDA context and module load, so they are much closer to per-kernel
latency than the earlier end-to-end binary timings.

## What I learned

- **Numerical stability is not optional.** The stable softmax form is the difference between correct
  probabilities and overflow.
- **GPU reductions are hierarchical.** Warp shuffles are great within a warp, but block-wide results
  still need shared memory coordination.
- **Communication patterns become clearer when made concrete.** Ring allreduce felt abstract until I
  walked through a 3-worker example by hand.
- **Systems bugs usually sit at boundaries.** The hardest issues were CUDA version compatibility,
  kernel symbol export, and launch assumptions like warp-sized execution.

## Project layout

```text
attention-lab/
├── Cargo.toml
├── build.rs
├── kernels/
│   └── softmax.cu
└── src/
    ├── main.rs
    ├── ring_allreduce.rs
    └── softmax.rs
```
