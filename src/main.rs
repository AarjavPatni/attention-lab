// Entry point — wires together:
//   1. ring allreduce (pure Rust, multi-threaded)
//   2. softmax kernel (CUDA C, called via cudarc — feature-gated)

mod ring_allreduce;
#[cfg(feature = "cuda")]
mod softmax;

use std::env;
use std::time::Instant;

use ring_allreduce::run_ring_allreduce;

fn run_demo() {
    let world_size = 4;
    let inputs: Vec<Vec<f32>> = vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
    ];

    let results = run_ring_allreduce(inputs)
        .into_iter()
        .enumerate()
        .collect::<Vec<_>>();

    println!("ring allreduce — {world_size} workers");
    for (rank, data) in &results {
        println!("  worker {rank}: {data:?}");
    }

    #[cfg(feature = "cuda")]
    {
        println!("\nsoftmax kernel — 2 rows × 4 cols");
        let input = vec![1.0f32, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0];
        match softmax::run_softmax(&input, 2, 4) {
            Ok(out) => {
                println!("  row 0: {:?}", &out[0..4]);
                println!("  row 1: {:?}", &out[4..8]);
            }
            Err(e) => eprintln!("  cuda error: {e}"),
        }
    }
}

fn benchmark_ring() {
    let cases = [(4usize, 1_024usize), (4, 16_384), (8, 16_384), (8, 262_144)];

    println!("| world_size | vec_len | iterations | median_us | p95_us | min_us | max_us |");
    println!("| ---------- | ------- | ---------- | --------- | ------ | ------ | ------ |");

    for (world_size, vec_len) in cases {
        let base_inputs: Vec<Vec<f32>> = (0..world_size)
            .map(|rank| {
                (0..vec_len)
                    .map(|i| rank as f32 + (i % 17) as f32)
                    .collect::<Vec<_>>()
            })
            .collect();

        let warmup = 5;
        let iterations = 30;

        for _ in 0..warmup {
            let _ = run_ring_allreduce(base_inputs.clone());
        }

        let expected: Vec<f32> = (0..vec_len)
            .map(|i| {
                (0..world_size)
                    .map(|rank| rank as f32 + (i % 17) as f32)
                    .sum()
            })
            .collect();
        let results = run_ring_allreduce(base_inputs.clone());
        for result in &results {
            assert_eq!(result, &expected, "ring allreduce produced wrong output");
        }

        let mut samples_us = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            let t0 = Instant::now();
            let _ = run_ring_allreduce(base_inputs.clone());
            samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }

        samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_us = samples_us[iterations / 2];
        let p95_us = samples_us[((iterations as f64 * 0.95).ceil() as usize).saturating_sub(1)];
        let min_us = samples_us[0];
        let max_us = samples_us[iterations - 1];

        println!(
            "| {world_size} | {vec_len} | {iterations} | {:.2} | {:.2} | {:.2} | {:.2} |",
            median_us, p95_us, min_us, max_us
        );
    }
}

#[cfg(feature = "cuda")]
fn benchmark_softmax() {
    let cases = [(128usize, 128usize), (1_024, 1_024), (4_096, 1_024)];

    println!("| rows | cols | iterations | median_us | p95_us | min_us | max_us |");
    println!("| ---- | ---- | ---------- | --------- | ------ | ------ | ------ |");

    for (rows, cols) in cases {
        let benchmark = softmax::benchmark_softmax(rows, cols, 10, 100).unwrap();
        println!(
            "| {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} |",
            benchmark.rows,
            benchmark.cols,
            benchmark.iterations,
            benchmark.median_us,
            benchmark.p95_us,
            benchmark.min_us,
            benchmark.max_us
        );
    }
}

fn main() {
    match env::args().nth(1).as_deref() {
        Some("bench-ring") => benchmark_ring(),
        #[cfg(feature = "cuda")]
        Some("bench-softmax") => benchmark_softmax(),
        _ => run_demo(),
    }
}
