use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=cuda/bin_gpu.cpp");
    if env::var_os("CARGO_FEATURE_GPU").is_none() {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out_dir.join("bin_gpu.o");
    let lib = out_dir.join("libbingpu.a");

    // Locate user-space pip nvidia packages (or CUDA_HOME)
    let nv_base = env::var("BINTRAIN_NVIDIA_DIR").unwrap_or_else(|_| {
        "/home/ubuntu/.local/lib/python3.10/site-packages/nvidia".to_string()
    });
    let rt_inc = format!("{nv_base}/cuda_runtime/include");
    let nvcc_inc = format!("{nv_base}/cuda_nvcc/include");
    let blas_inc = format!("{nv_base}/cublas/include");
    let nvrtc_inc = format!("{nv_base}/cuda_nvrtc/include");
    let cccl_inc = format!("{nv_base}/cuda_cccl/include");
    let rt_lib = format!("{nv_base}/cuda_runtime/lib");
    let blas_lib = format!("{nv_base}/cublas/lib");
    let nvrtc_lib = format!("{nv_base}/cuda_nvrtc/lib");

    let status = Command::new("g++")
        .args([
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-c",
            "cuda/bin_gpu.cpp",
            "-o",
            obj.to_str().unwrap(),
            &format!("-I{rt_inc}"),
            &format!("-I{nvcc_inc}"),
            &format!("-I{blas_inc}"),
            &format!("-I{nvrtc_inc}"),
            &format!("-I{cccl_inc}"),
        ])
        .status()
        .expect("failed to invoke g++");
    assert!(status.success(), "g++ failed compiling cuda/bin_gpu.cpp");

    let status = Command::new("ar")
        .args(["rcs", lib.to_str().unwrap(), obj.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libbingpu.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bingpu");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-arg={rt_lib}/libcudart.so.12");
    println!("cargo:rustc-link-arg={blas_lib}/libcublas.so.12");
    println!("cargo:rustc-link-arg={nvrtc_lib}/libnvrtc.so.12");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rt_lib}:{blas_lib}:{nvrtc_lib}");
}
