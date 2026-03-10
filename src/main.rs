// Entry point — wires together:
//   1. ring allreduce (pure Rust, multi-threaded)
//   2. softmax kernel (CUDA C, called via cudarc — feature-gated)

mod ring_allreduce;
#[cfg(feature = "cuda")]
mod softmax;

use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use ring_allreduce::ring_allreduce;

fn main() {
    let world_size = 4;
    let inputs: Vec<Vec<f32>> = vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
    ];

    // Build N mpsc channels arranged in a ring.
    // Channel i: worker i sends on tx[i], right neighbor receives on rx[i].
    let mut txs = Vec::with_capacity(world_size);
    let rxs: Arc<Vec<Mutex<Option<mpsc::Receiver<Vec<f32>>>>>> = Arc::new(
        (0..world_size)
            .map(|_| {
                let (tx, rx) = mpsc::channel::<Vec<f32>>();
                txs.push(tx);
                Mutex::new(Some(rx))
            })
            .collect(),
    );

    let mut handles = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let mut data = inputs[rank].clone();
        // Worker i sends on tx[i] (→ right neighbor)
        let send = txs[rank].clone();
        // Worker i receives on rx[(i + N - 1) % N] (← left neighbor)
        let recv_idx = (rank + world_size - 1) % world_size;
        let rxs = Arc::clone(&rxs);

        let h = thread::spawn(move || {
            let recv = rxs[recv_idx].lock().unwrap().take().unwrap();
            ring_allreduce(&mut data, rank, world_size, &send, &recv);
            (rank, data)
        });
        handles.push(h);
    }

    drop(txs);

    let mut results: Vec<(usize, Vec<f32>)> =
        handles.into_iter().map(|h| h.join().unwrap()).collect();
    results.sort_by_key(|(rank, _)| *rank);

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
