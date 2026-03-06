// Entry point — will wire together:
//   1. softmax kernel (CUDA C, called via cudarc)
//   2. ring allreduce (pure Rust, multi-process)

mod ring_allreduce;

fn main() {
    println!("attention-lab: kernel + distributed playground");
}
