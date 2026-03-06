// build.rs — compiles CUDA kernels to PTX before the Rust build
// This runs automatically when you `cargo build`

fn main() {
    println!("cargo:rerun-if-changed=kernels/softmax.cu");

    // Only attempt CUDA compilation if nvcc is available
    // (allows `cargo check` to work on machines without CUDA)
    if std::process::Command::new("nvcc")
        .arg("--version")
        .status()
        .is_ok()
    {
        let status = std::process::Command::new("nvcc")
            .args([
                "--ptx", // compile to PTX (portable CUDA assembly)
                "-o",
                "kernels/softmax.ptx",
                "kernels/softmax.cu",
            ])
            .status()
            .expect("nvcc failed");

        assert!(status.success(), "nvcc compilation failed");
        println!("cargo:rerun-if-changed=kernels/softmax.ptx");
    }
}
