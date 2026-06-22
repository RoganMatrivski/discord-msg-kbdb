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
/// GPU EP fails. So we just put the GPU EP first (when requested) and let
/// `ort` handle the fallback — no need to hard-branch on success/failure.
///
/// - Linux: WebGPU (backs onto Vulkan/OpenGL via Mesa) first, then CPU.
/// - Windows: DirectML first, then CPU.
/// - `Accel::Cpu` / unsupported OS: empty list -> CPU only.
pub fn execution_providers_for(
    accel: Accel,
) -> Vec<ort::execution_providers::ExecutionProviderDispatch> {
    #[cfg(feature = "accel")]
    let mut providers = Vec::new();
    #[cfg(not(feature = "accel"))]
    let providers = Vec::new();

    if accel == Accel::Gpu {
        #[cfg(all(target_os = "linux", feature = "accel"))]
        {
            use ort::ep::WebGPU;
            tracing::info!("GPU acceleration requested: trying WebGPU execution provider (Linux)");
            providers.push(WebGPU::default().into());
        }
        #[cfg(all(target_os = "windows", feature = "accel"))]
        {
            use ort::ep::DirectML;
            tracing::info!(
                "GPU acceleration requested: trying DirectML execution provider (Windows)"
            );
            providers.push(DirectML::default().into());
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), feature = "accel")))]
        {
            tracing::warn!(
                "GPU acceleration requested but this binary was built without the `accel` feature \
                 (or isn't on a supported OS); using CPU"
            );
        }
    }
    providers
}
