//! Free memory of NVIDIA devices, from the driver's management library.
//!
//! On Windows `cuMemGetInfo` ignores memory that other programs use, and it needs a context that
//! takes some hundred megabytes itself.

use libloading::{Library, Symbol};
use std::ffi::{CString, c_char, c_int, c_void};

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

/// Bytes that no program uses on the device at `pci_bus_id`.
pub(crate) fn free_bytes(pci_bus_id: &str) -> Option<u64> {
    let name = if cfg!(windows) {
        "nvml.dll"
    } else {
        "libnvidia-ml.so.1"
    };
    let id = CString::new(pci_bus_id).ok()?;
    // SAFETY: the signatures match nvml.h, and every pointer outlives its call.
    unsafe {
        let library = Library::new(name).ok()?;
        let init: Symbol<unsafe extern "C" fn() -> c_int> = library.get(b"nvmlInit_v2").ok()?;
        let find: Symbol<unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int> =
            library.get(b"nvmlDeviceGetHandleByPciBusId_v2").ok()?;
        let query: Symbol<unsafe extern "C" fn(*mut c_void, *mut Memory) -> c_int> =
            library.get(b"nvmlDeviceGetMemoryInfo").ok()?;
        let shutdown: Symbol<unsafe extern "C" fn() -> c_int> =
            library.get(b"nvmlShutdown").ok()?;
        if init() != 0 {
            return None;
        }
        let mut device = std::ptr::null_mut();
        let mut memory = Memory::default();
        let found = find(id.as_ptr(), &mut device) == 0 && query(device, &mut memory) == 0;
        shutdown();
        (found && memory.total > 0).then_some(memory.free)
    }
}
