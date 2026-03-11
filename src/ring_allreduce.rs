// Ring AllReduce — implemented from scratch using message passing
//
// Algorithm (2 phases, N workers):
//   Phase 1 — Scatter-reduce: N-1 steps, each worker sends one chunk
//             to its right neighbor and adds the chunk it receives
//             from its left neighbor into its own buffer.
//   Phase 2 — AllGather:      N-1 steps, each worker sends its
//             fully-reduced chunk around the ring, overwriting
//             neighbors' buffers until everyone has all chunks.

use std::sync::mpsc::{Receiver, Sender};

pub fn ring_allreduce(
    data: &mut Vec<f32>,
    rank: usize,
    world_size: usize,
    send: &Sender<Vec<f32>>,
    recv: &Receiver<Vec<f32>>,
) {
    let chunk_size = data.len() / world_size;

    // Phase 1 — Scatter-reduce
    // After N-1 steps, each worker holds one fully-summed chunk.
    // At step s: send chunk (rank - s) % N, receive and add chunk (rank - s - 1) % N.
    for s in 0..world_size - 1 {
        let send_idx = (rank as i64 - s as i64).rem_euclid(world_size as i64) as usize;
        let recv_idx = (rank as i64 - s as i64 - 1).rem_euclid(world_size as i64) as usize;

        let chunk = data[send_idx * chunk_size..(send_idx + 1) * chunk_size].to_vec();
        send.send(chunk).unwrap();

        let received = recv.recv().unwrap();
        for (dst, src) in data[recv_idx * chunk_size..(recv_idx + 1) * chunk_size]
            .iter_mut()
            .zip(received.iter())
        {
            *dst += src;
        }
    }

    // Phase 2 — AllGather
    // Each worker circulates its fully-reduced chunk around the ring,
    // overwriting neighbors' buffers until everyone has all chunks.
    // At step s: send chunk (rank - s + 1) % N, receive and overwrite chunk (rank - s) % N.
    for s in 0..world_size - 1 {
        let send_idx = (rank as i64 - s as i64 + 1).rem_euclid(world_size as i64) as usize;
        let recv_idx = (rank as i64 - s as i64).rem_euclid(world_size as i64) as usize;

        let chunk = data[send_idx * chunk_size..(send_idx + 1) * chunk_size].to_vec();
        send.send(chunk).unwrap();

        let received = recv.recv().unwrap();
        data[recv_idx * chunk_size..(recv_idx + 1) * chunk_size].copy_from_slice(&received);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;

    fn run_allreduce(inputs: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let world_size = inputs.len();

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

        let mut thread_handles = Vec::with_capacity(world_size);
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
                data
            });
            thread_handles.push(h);
        }

        // Drop sender clones so channels close after threads finish.
        drop(txs);

        thread_handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    }

    #[test]
    fn three_workers_sum_correctly() {
        // Element-wise sum: [10+1+4, 20+2+5, 30+3+6] = [15, 27, 39]
        let inputs = vec![
            vec![10.0, 20.0, 30.0],
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
        ];
        let results = run_allreduce(inputs);
        for (rank, result) in results.iter().enumerate() {
            assert_eq!(
                result,
                &vec![15.0, 27.0, 39.0],
                "worker {rank} got wrong result"
            );
        }
    }

    #[test]
    fn four_workers_sum_correctly() {
        // 4 workers × [1,2,3,4] → everyone gets [4, 8, 12, 16]
        let inputs = vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1.0, 2.0, 3.0, 4.0],
        ];
        let results = run_allreduce(inputs);
        for (rank, result) in results.iter().enumerate() {
            assert_eq!(
                result,
                &vec![4.0, 8.0, 12.0, 16.0],
                "worker {rank} got wrong result"
            );
        }
    }
}
