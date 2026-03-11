# attention-lab

GPU kernel + distributed collective playground.

## What is implemented
- Part 1: fused row-wise softmax kernel in `kernels/softmax.cu`
- Part 2: ring allreduce in `src/ring_allreduce.rs` using threads + `std::sync::mpsc`

## Verification
- GPU test run (remote RTX 3090): `cargo test --features cuda`

## Benchmarks

### Local benchmark (M2 Pro, macOS)

What was measured: release binary runtime on your machine (CPU path only).

Command used:

```bash
cargo build --release
python3 - <<'PY'
import subprocess, time, statistics
for _ in range(5):
    subprocess.run(['./target/release/attention_lab'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
runs = 30
samples = []
for _ in range(runs):
    t0 = time.perf_counter()
    subprocess.run(['./target/release/attention_lab'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    samples.append((time.perf_counter()-t0)*1000)
s = sorted(samples)
trim = s[3:-3]
print(f'LOCAL_MEDIAN_MS={statistics.median(samples):.3f}')
print(f'LOCAL_P95_MS={s[int(0.95*len(s))-1]:.3f}')
print(f'LOCAL_TRIMMED_AVG_MS={statistics.mean(trim):.3f}')
print(f'LOCAL_MIN_MS={min(samples):.3f}')
print(f'LOCAL_MAX_MS={max(samples):.3f}')
PY
```

Observed results:

- median: `2.606 ms`
- p95: `2.938 ms`
- trimmed avg: `2.541 ms`
- min: `2.222 ms`
- max: `3.226 ms`

### GPU benchmark (remote RTX 3090 over SSH)

What was measured: CUDA-enabled release binary runtime on remote GPU host.

Command used:

```bash
ssh -p 34046 root@74.48.78.46 "source \$HOME/.cargo/env && cd /workspace/attention-lab && cargo build --release --features cuda"
ssh -p 34046 root@74.48.78.46 "python3 - <<'PY'
import subprocess, time, statistics
for _ in range(5):
    subprocess.run(['/workspace/attention-lab/target/release/attention_lab'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
runs = 30
samples = []
for _ in range(runs):
    t0 = time.perf_counter()
    subprocess.run(['/workspace/attention-lab/target/release/attention_lab'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    samples.append((time.perf_counter()-t0)*1000)
s = sorted(samples)
trim = s[3:-3]
print(f'GPU_MEDIAN_MS={statistics.median(samples):.3f}')
print(f'GPU_P95_MS={s[int(0.95*len(s))-1]:.3f}')
print(f'GPU_TRIMMED_AVG_MS={statistics.mean(trim):.3f}')
print(f'GPU_MIN_MS={min(samples):.3f}')
print(f'GPU_MAX_MS={max(samples):.3f}')
PY"
```

Observed results:

- median: `325.523 ms`
- p95: `390.465 ms`
- trimmed avg: `330.715 ms`
- min: `319.487 ms`
- max: `456.457 ms`

Note: both benchmarks above are end-to-end binary runtime (process startup + setup), not isolated per-kernel latency.
