//! Memory that the operating system can still promise.
//!
//! Windows backs every byte of VRAM with commit, which is RAM plus page file. Once that is used up,
//! allocations fail in all programs, however much VRAM is free.

/// Bytes that can still be committed, on systems with a hard limit.
#[cfg(windows)]
pub(crate) fn available_bytes() -> Option<u64> {
    /// `MEMORYSTATUSEX`
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        total_physical: u64,
        available_physical: u64,
        total_commit: u64,
        available_commit: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended: u64,
    }
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        ..MemoryStatus::default()
    };
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    // SAFETY: `status` matches the definition in sysinfoapi.h and has the length that the call expects.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0).then_some(status.available_commit)
}

#[cfg(not(windows))]
pub(crate) fn available_bytes() -> Option<u64> {
    None
}
