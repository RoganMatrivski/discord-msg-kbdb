/// Embedding acceleration backend. Defaults to CPU; wire this up to a CLI
/// flag / env var to let the user opt into GPU acceleration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Accel {
    #[default]
    Cpu,
    Gpu,
}

/// Builds the execution-provider list for the given acceleration choice.
///
/// `ort` registers EPs in the order given and falls back automatically:
/// if an EP doesn't support an op (or fails to register at all), it falls
/// through to the next one in the list, and finally to plain CPU if every
/// EP fails. So we just put the GPU EP first (when requested) and let
/// `ort` handle the fallback -- no need to hard-branch on success/failure.
///
/// XNNPACK is registered unconditionally, regardless of `accel`: it's a
/// CPU-optimized EP (no GPU/driver dependency), so there's no reason to
/// gate it behind a GPU opt-in -- if the binary was built with a feature
/// that includes it, use it.
///
/// Whether a GPU EP is compiled in is decided once, in build.rs, which
/// maps the platform feature selected in Cargo.toml (e.g. `windows-x64`,
/// `linux-x64-webgpu`) to a single `has_gpu_ep` cfg. Adding a new
/// platform feature later only means updating build.rs -- nothing here
/// needs to change.
pub fn execution_providers_for(
    accel: Accel,
) -> Vec<ort::execution_providers::ExecutionProviderDispatch> {
    let mut providers = Vec::new();

    if accel == Accel::Gpu {
        #[cfg(all(target_os = "windows", has_gpu_ep))]
        {
            use ort::ep::DirectML;
            tracing::info!(
                "GPU acceleration requested: trying DirectML execution provider (Windows)"
            );
            providers.push(DirectML::default().into());
        }

        #[cfg(all(target_os = "linux", has_gpu_ep))]
        {
            use ort::ep::WebGPU;
            tracing::info!("GPU acceleration requested: trying WebGPU execution provider (Linux)");
            providers.push(WebGPU::default().into());
        }

        #[cfg(all(target_os = "macos", has_gpu_ep))]
        {
            use ort::ep::WebGPU;
            tracing::info!("GPU acceleration requested: trying WebGPU execution provider (macOS)");
            providers.push(WebGPU::default().into());
        }

        #[cfg(not(has_gpu_ep))]
        {
            tracing::warn!(
                "GPU acceleration requested but this binary wasn't built with a matching \
                 platform feature (see Cargo.toml); using CPU"
            );
        }
    }

    // XNNPACK: CPU-optimized EP, safe to always try regardless of `accel`.
    #[cfg(has_xnnpack)]
    {
        use ort::ep::XNNPACK;
        providers.push(XNNPACK::default().into());
    }

    providers
}
