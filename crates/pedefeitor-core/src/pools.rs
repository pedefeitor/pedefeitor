//! Darwin Asymmetric Firestorm (P-core) / Icestorm (E-core) QoS thread pools.
//!
//! Exposes `p_core_pool()` (`hw.perflevel0.physicalcpu`, `QOS_CLASS_USER_INTERACTIVE`) and
//! `e_core_pool()` (`hw.perflevel1.physicalcpu`, `QOS_CLASS_UTILITY`) on native targets, with
//! graceful single-threaded execution on `wasm32`.

pub use crate::platform::{CpuTopology, ThreadQos, set_current_thread_qos};

#[cfg(not(target_arch = "wasm32"))]
pub use crate::platform::EnginePools;

/// Query detected host CPU topology (`hw.perflevel0/1.physicalcpu` on macOS).
#[inline]
pub fn topology() -> CpuTopology {
    #[cfg(not(target_arch = "wasm32"))]
    {
        EnginePools::global().topology()
    }
    #[cfg(target_arch = "wasm32")]
    {
        CpuTopology::detect()
    }
}

/// Primary latency-critical Firestorm P-core `rayon::ThreadPool` (`QOS_CLASS_USER_INTERACTIVE`).
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn p_core_pool() -> &'static rayon::ThreadPool {
    EnginePools::global().primary()
}

/// Background Icestorm E-core `rayon::ThreadPool` (`QOS_CLASS_UTILITY`) for APFS `madvise`
/// prefetching, hardware `AppleJPEG` / `IOSurface` decode, and speculative lookahead decompression.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn e_core_pool() -> &'static rayon::ThreadPool {
    EnginePools::global().prefetch()
}

/// Execute `op` on the primary Firestorm P-core pool (or inline on `wasm32`).
#[inline]
pub fn install_p_cores<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    #[cfg(not(target_arch = "wasm32"))]
    {
        EnginePools::global().install_primary(op)
    }
    #[cfg(target_arch = "wasm32")]
    {
        op()
    }
}

/// Execute `op` on the background Icestorm E-core pool (or inline on `wasm32`).
#[inline]
pub fn install_e_cores<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    #[cfg(not(target_arch = "wasm32"))]
    {
        e_core_pool().install(op)
    }
    #[cfg(target_arch = "wasm32")]
    {
        op()
    }
}

/// Spawn a fire-and-forget background task onto the Icestorm E-core pool (no-op inline on `wasm32`).
#[inline]
pub fn spawn_e_cores(op: impl FnOnce() + Send + 'static) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        e_core_pool().spawn(op);
    }
    #[cfg(target_arch = "wasm32")]
    {
        op();
    }
}
