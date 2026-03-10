// Fused softmax kernel — Rust glue layer (cudarc 0.12)
//
// Loads the pre-compiled PTX produced by build.rs (nvcc --ptx),
// allocates device memory, launches the kernel, and copies results back.
//
// Only compiled when --features cuda is passed; cargo check works without it.

use cudarc::driver::{CudaContext, DriverError, LaunchConfig};
use cudarc::nvrtc::Ptx;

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
    let threads = cols.min(256) as u32;
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };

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
