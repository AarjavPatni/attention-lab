// Fused softmax kernel — Rust glue layer (cudarc 0.19)
//
// Loads the pre-compiled PTX produced by build.rs (nvcc --ptx),
// allocates device memory, launches the kernel, and copies results back.
//
// Only compiled when --features cuda is passed; cargo check works without it.

use std::time::Instant;

use cudarc::driver::{CudaContext, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

pub struct SoftmaxBenchmark {
    pub rows: usize,
    pub cols: usize,
    pub iterations: usize,
    pub median_us: f64,
    pub p95_us: f64,
    pub min_us: f64,
    pub max_us: f64,
}

fn benchmark_config(rows: usize, cols: usize) -> LaunchConfig {
    let threads = cols.clamp(32, 256) as u32;
    LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Run row-wise softmax on the host slice `input` (shape: rows × cols).
/// Returns a flat Vec<f32> of the same shape with softmax applied per row.
pub fn run_softmax(input: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, DriverError> {
    assert_eq!(
        input.len(),
        rows * cols,
        "input length must equal rows * cols"
    );

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    // Load the PTX compiled by build.rs.
    let ptx = Ptx::from_file("kernels/softmax.ptx");
    let module = ctx.load_module(ptx)?;
    let kernel = module.load_function("softmax_kernel")?;

    let input_dev = stream.clone_htod(input)?;
    let mut output_dev = stream.alloc_zeros::<f32>(rows * cols)?;

    // One block per row, up to 256 threads per block.
    let cfg = benchmark_config(rows, cols);

    let num_cols = cols as i32;
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&input_dev)
            .arg(&mut output_dev)
            .arg(&num_cols)
            .launch(cfg)
    }?;

    let output = stream.clone_dtoh(&output_dev)?;
    Ok(output)
}

pub fn benchmark_softmax(
    rows: usize,
    cols: usize,
    warmup: usize,
    iterations: usize,
) -> Result<SoftmaxBenchmark, DriverError> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    let ptx = Ptx::from_file("kernels/softmax.ptx");
    let module = ctx.load_module(ptx)?;
    let kernel = module.load_function("softmax_kernel")?;

    let input: Vec<f32> = (0..rows * cols)
        .map(|i| (i % cols) as f32 / cols as f32)
        .collect();
    let input_dev = stream.clone_htod(&input)?;
    let mut output_dev = stream.alloc_zeros::<f32>(rows * cols)?;
    let cfg = benchmark_config(rows, cols);
    let num_cols = cols as i32;

    for _ in 0..warmup {
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&input_dev)
                .arg(&mut output_dev)
                .arg(&num_cols)
                .launch(cfg)
        }?;
    }
    stream.synchronize()?;

    let mut samples_us = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&input_dev)
                .arg(&mut output_dev)
                .arg(&num_cols)
                .launch(cfg)
        }?;
        stream.synchronize()?;
        samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }

    let mut output = stream.clone_dtoh(&output_dev)?;
    let first_row_sum: f32 = output.drain(..cols).sum();
    assert!(
        (first_row_sum - 1.0).abs() < 1e-4,
        "first row sum was {first_row_sum}"
    );

    samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_us = samples_us[iterations / 2];
    let p95_us = samples_us[((iterations as f64 * 0.95).ceil() as usize).saturating_sub(1)];
    let min_us = samples_us[0];
    let max_us = samples_us[iterations - 1];

    Ok(SoftmaxBenchmark {
        rows,
        cols,
        iterations,
        median_us,
        p95_us,
        min_us,
        max_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn single_row_sums_to_one() {
        let input = vec![1.0f32, 2.0, 3.0, 4.0];
        let result = run_softmax(&input, 1, 4).unwrap();
        let sum: f32 = result.iter().sum();
        assert!(approx_eq(sum, 1.0), "softmax row sum was {sum}");
    }

    #[test]
    fn two_rows_each_sum_to_one() {
        let input = vec![1.0f32, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0];
        let result = run_softmax(&input, 2, 4).unwrap();
        for row in 0..2 {
            let sum: f32 = result[row * 4..(row + 1) * 4].iter().sum();
            assert!(approx_eq(sum, 1.0), "row {row} sum was {sum}");
        }
    }

    #[test]
    fn uniform_input_gives_equal_outputs() {
        // softmax([c, c, c, c]) = [0.25, 0.25, 0.25, 0.25] for any c
        let input = vec![5.0f32; 4];
        let result = run_softmax(&input, 1, 4).unwrap();
        for &v in &result {
            assert!(approx_eq(v, 0.25), "expected 0.25 got {v}");
        }
    }
}
