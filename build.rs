use std::env;

/// All platform features defined in Cargo.toml. Every one of them enables
/// `ort/xnnpack` (see Cargo.toml comments) and Windows ones also enable
/// `ort/directml`, so this single list backs both cfg checks below.
const PLATFORM_FEATURES: &[&str] = &[
    "CARGO_FEATURE_WINDOWS_X64",
    "CARGO_FEATURE_WINDOWS_X64_CUDA",
    "CARGO_FEATURE_WINDOWS_X64_WEBGPU",
    "CARGO_FEATURE_WINDOWS_ARM64",
    "CARGO_FEATURE_MACOS_X64",
    "CARGO_FEATURE_MACOS_ARM64",
    "CARGO_FEATURE_MACOS_ARM64_WEBGPU",
    "CARGO_FEATURE_LINUX_X64",
    "CARGO_FEATURE_LINUX_X64_CUDA",
    "CARGO_FEATURE_LINUX_X64_WEBGPU",
    "CARGO_FEATURE_LINUX_ARM64",
];

fn main() {
    // Declare custom cfgs so `cargo check`/clippy don't warn about
    // "unexpected cfg" (see: rustc-check-cfg).
    println!("cargo::rustc-check-cfg=cfg(has_gpu_ep)");
    println!("cargo::rustc-check-cfg=cfg(has_xnnpack)");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // GPU EP availability: which platform feature(s) imply a usable GPU EP
    // for THIS target_os. Add new GPU-capable platform features here.
    let has_gpu_ep = match target_os.as_str() {
        "windows" => {
            env::var("CARGO_FEATURE_WINDOWS_X64").is_ok()
                || env::var("CARGO_FEATURE_WINDOWS_X64_CUDA").is_ok()
                || env::var("CARGO_FEATURE_WINDOWS_X64_WEBGPU").is_ok()
                || env::var("CARGO_FEATURE_WINDOWS_ARM64").is_ok()
        }
        "linux" => env::var("CARGO_FEATURE_LINUX_X64_WEBGPU").is_ok(),
        "macos" => env::var("CARGO_FEATURE_MACOS_ARM64_WEBGPU").is_ok(),
        _ => false,
    };

    // XNNPACK availability: every platform feature enables it, regardless
    // of OS -- so it's just "was any platform feature selected at all".
    let has_xnnpack = PLATFORM_FEATURES.iter().any(|f| env::var(f).is_ok());

    if has_gpu_ep {
        println!("cargo::rustc-cfg=has_gpu_ep");
    }
    if has_xnnpack {
        println!("cargo::rustc-cfg=has_xnnpack");
    }
}
