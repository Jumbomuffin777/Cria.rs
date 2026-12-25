//! Free memory of NVIDIA devices, from the driver's management library.
//!
//! On Windows `cuMemGetInfo` ignores memory that other programs use, and it needs a context that
//! takes some hundred megabytes itself.

use libloading::{Library, Symbol};
use std::ffi::{CStr, CString, c_char, c_int, c_void};

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

fn library() -> Option<Library> {
    let name = if cfg!(windows) {
        "nvml.dll"
    } else {
        "libnvidia-ml.so.1"
    };
    // SAFETY: loading the driver's library has no preconditions.
    unsafe { Library::new(name).ok() }
}

/// Run `query` between the library's start and stop calls.
///
/// # Safety
///
/// `query` must use the library's functions with their signatures from nvml.h.
unsafe fn with<T>(query: impl FnOnce(&Library) -> Option<T>) -> Option<T> {
    let library = library()?;
    // SAFETY: both functions take no arguments and return a status.
    unsafe {
        let init: Symbol<unsafe extern "C" fn() -> c_int> = library.get(b"nvmlInit_v2").ok()?;
        let shutdown: Symbol<unsafe extern "C" fn() -> c_int> =
            library.get(b"nvmlShutdown").ok()?;
        if init() != 0 {
            return None;
        }
        let result = query(&library);
        shutdown();
        result
    }
}

/// Bytes that no program uses on the device at `pci_bus_id`.
pub(crate) fn free_bytes(pci_bus_id: &str) -> Option<u64> {
    let id = CString::new(pci_bus_id).ok()?;
    // SAFETY: the signatures match nvml.h, and every pointer outlives its call.
    unsafe {
        with(|library| {
            let find: Symbol<unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int> =
                library.get(b"nvmlDeviceGetHandleByPciBusId_v2").ok()?;
            let query: Symbol<unsafe extern "C" fn(*mut c_void, *mut Memory) -> c_int> =
                library.get(b"nvmlDeviceGetMemoryInfo").ok()?;
            let mut device = std::ptr::null_mut();
            let mut memory = Memory::default();
            let found = find(id.as_ptr(), &mut device) == 0 && query(device, &mut memory) == 0;
            (found && memory.total > 0).then_some(memory.free)
        })
    }
}

/// Version of the display driver, for example `621.47`.
pub(crate) fn driver_version() -> Option<String> {
    // SAFETY: the signature matches nvml.h, and the library terminates the string within `len`.
    unsafe {
        with(|library| {
            let query: Symbol<unsafe extern "C" fn(*mut c_char, u32) -> c_int> =
                library.get(b"nvmlSystemGetDriverVersion").ok()?;
            let mut text = [0 as c_char; 96];
            if query(text.as_mut_ptr(), text.len() as u32) != 0 {
                return None;
            }
            let version = CStr::from_ptr(text.as_ptr()).to_str().ok()?;
            Some(version.to_owned())
        })
    }
}
