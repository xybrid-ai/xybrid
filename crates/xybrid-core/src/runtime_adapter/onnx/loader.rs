//! Loads ONNX Runtime once per process and reports a failure as an error.
//!
//! Off Apple platforms, where ONNX Runtime is linked in, `ort` opens the
//! shared library on first use and panics when it cannot. The panic also
//! poisons `ort`'s environment, so every later session panics too. Sessions
//! are therefore opened through [`session_builder`], or after
//! [`ensure_onnx_runtime`], and never with `Session::builder()` alone.

use ort::session::{builder::SessionBuilder, Session};

use crate::runtime_adapter::{AdapterError, AdapterResult};

/// Loads ONNX Runtime, or returns why it cannot be loaded.
///
/// Call this before any other `ort` API. Linux, Windows and Android open the
/// first of these, without trying the next one if it fails:
///
/// 1. the path in `ORT_DYLIB_PATH`;
/// 2. on Linux and Windows, `libonnxruntime.so` or `onnxruntime.dll` beside
///    the library that contains xybrid, then beside the executable. The copy
///    that ships with the Flutter plugin, `libxybrid_onnxruntime.so` or
///    `xybrid_onnxruntime.dll`, comes first in each folder;
/// 3. the same file name on the system's library search path.
///
/// An application that already loaded ONNX Runtime with `ort::init_from`, or
/// supplied an API with `ort::set_api`, keeps its own. If its `init_from`
/// failed, no later call can load a library and sessions panic.
///
/// # Errors
///
/// Returns [`AdapterError::RuntimeError`] when the library is missing, cannot
/// be opened or is too old. `ort` cannot load a second library after a failed
/// attempt, so the first result holds until the process restarts.
pub fn ensure_onnx_runtime() -> AdapterResult<()> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        ort::init().commit();
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        static LOADED: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
        LOADED
            .get_or_init(dynamic::load)
            .clone()
            .map_err(AdapterError::RuntimeError)
    }
}

/// `Session::builder()` once ONNX Runtime is known to be loaded.
pub(crate) fn session_builder() -> AdapterResult<SessionBuilder> {
    ensure_onnx_runtime()?;
    Session::builder()
        .map_err(|e| AdapterError::RuntimeError(format!("Failed to create session builder: {e}")))
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod dynamic {
    use std::error::Error;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    const LIBRARY: &str = if cfg!(windows) {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    };

    /// The Flutter plugin's copy (bindings/flutter/cmake/onnxruntime.cmake).
    /// Flutter puts every plugin's libraries in one folder, and another
    /// plugin's [`LIBRARY`] can be too old or too new.
    #[cfg(any(target_os = "linux", windows))]
    const PLUGIN_LIBRARY: &str = if cfg!(windows) {
        "xybrid_onnxruntime.dll"
    } else {
        "libxybrid_onnxruntime.so"
    };

    /// Opens the library and commits `ort`'s default environment.
    pub(super) fn load() -> Result<(), String> {
        let path = library_path(std::env::var_os("ORT_DYLIB_PATH"));
        if path.is_relative() {
            // `ort` panics on a relative path when it cannot read the
            // executable's own, as in a sandbox without /proc.
            std::env::current_exe().map_err(|error| {
                format!(
                    "ONNX Runtime could not be loaded: the executable's path is unknown \
                     ({error}). Set ORT_DYLIB_PATH to the full path of {LIBRARY}, then restart"
                )
            })?;
        }
        match ort::init_from(&path) {
            Ok(environment) => {
                environment.commit();
                Ok(())
            }
            // False means the application has set its own API, so no library is
            // needed. Otherwise this installs one that answers every call with
            // an error, and `ort` used elsewhere in the process cannot panic.
            Err(_) if !ort::set_api(ort::sys::stub::api()) => Ok(()),
            Err(error) => Err(failure(&path, &error)),
        }
    }

    fn library_path(configured: Option<OsString>) -> PathBuf {
        match configured.filter(|path| !path.is_empty()) {
            // `ort` tries a relative path beside the executable first. Resolve
            // it the same way here, so an error names the file that was opened.
            Some(path) => std::env::current_exe()
                .ok()
                .and_then(|exe| Some(exe.parent()?.join(&path)))
                .filter(|path| path.exists())
                .unwrap_or_else(|| path.into()),
            None => bundled_library().unwrap_or_else(|| LIBRARY.into()),
        }
    }

    /// The library shipped with xybrid, if there is one. Chosen over the
    /// system's because Windows has an older `onnxruntime.dll` in System32.
    #[cfg(any(target_os = "linux", windows))]
    fn bundled_library() -> Option<PathBuf> {
        [module_path(), std::env::current_exe().ok()]
            .into_iter()
            .flatten()
            .flat_map(|path| [PLUGIN_LIBRARY, LIBRARY].map(|name| path.with_file_name(name)))
            .find(|path| path.is_file())
    }

    /// Android's loader already searches the app's native libraries.
    #[cfg(not(any(target_os = "linux", windows)))]
    fn bundled_library() -> Option<PathBuf> {
        None
    }

    /// The shared library that contains this code, for a plugin whose host
    /// executable is installed elsewhere. `None` when it is the executable:
    /// dladdr names that by argv[0], which can be any text its caller chose.
    #[cfg(target_os = "linux")]
    fn module_path() -> Option<PathBuf> {
        use std::ffi::{c_void, CStr, OsStr};
        use std::os::unix::ffi::OsStrExt;

        fn module_of(address: *const c_void) -> Option<libc::Dl_info> {
            let mut info = std::mem::MaybeUninit::uninit();
            // SAFETY: dladdr accepts any address and only compares it, `info`
            // is writable, and a non-zero result means it was filled.
            unsafe { (libc::dladdr(address, info.as_mut_ptr()) != 0).then(|| info.assume_init()) }
        }

        // SAFETY: getauxval only reads the values the kernel gave the process.
        let program_headers = unsafe { libc::getauxval(libc::AT_PHDR) };
        let executable = module_of(program_headers as *const c_void)?;
        let module = module_of(module_path as *const c_void)?;
        if module.dli_fbase == executable.dli_fbase || module.dli_fname.is_null() {
            return None;
        }
        // SAFETY: a non-null dli_fname is a C string that lives as long as the
        // module, which cannot be unloaded while its code is running.
        let name = unsafe { CStr::from_ptr(module.dli_fname) };
        // Relative when the host opened the library by a relative path.
        std::path::absolute(OsStr::from_bytes(name.to_bytes())).ok()
    }

    /// The DLL or executable that contains this code.
    #[cfg(windows)]
    fn module_path() -> Option<PathBuf> {
        use std::os::windows::ffi::OsStringExt;
        use windows_sys::Win32::System::LibraryLoader::{
            GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        };

        let mut module = std::ptr::null_mut();
        // SAFETY: with FROM_ADDRESS the name argument is an address inside the
        // module, here this function's own, and `module` is writable.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                module_path as *const u16,
                &mut module,
            )
        };
        if found == 0 {
            return None;
        }
        // The longest path Windows accepts, in UTF-16 units.
        let mut buffer = vec![0u16; 32_768];
        // SAFETY: `module` is a live handle and the size is the buffer's own.
        let length =
            unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), buffer.len() as u32) };
        let length = length as usize;
        (length > 0 && length < buffer.len()).then(|| OsString::from_wide(&buffer[..length]).into())
    }

    fn failure(path: &Path, error: &ort::Error) -> String {
        let mut message = format!("ONNX Runtime could not be loaded: {error}");
        let file = path.display().to_string();
        if !message.contains(&file) {
            message.push_str(&format!(" (opened `{file}`)"));
        }
        if let Some(reason) = system_reason(path) {
            message.push_str(&format!(" ({reason})"));
            if cfg!(windows) && path.is_file() {
                message.push_str(
                    ". It needs the Microsoft Visual C++ 2015-2022 Redistributable (x64)",
                );
            }
        }
        let minimum = ort::MINOR_VERSION;
        if cfg!(target_os = "android") {
            message.push_str(&format!(
                ". ONNX models need {LIBRARY} (ONNX Runtime 1.{minimum} or newer) \
                 in the app's native libraries"
            ));
        } else {
            message.push_str(&format!(
                ". Put {LIBRARY} (ONNX Runtime 1.{minimum} or newer) beside the application, \
                 or set ORT_DYLIB_PATH to its full path, then restart"
            ));
        }
        message
    }

    /// Why the system refused the library. `ort` reports only that it did.
    fn system_reason(path: &Path) -> Option<String> {
        // SAFETY: `ort` has just tried to open the same library, so this runs
        // no initialiser that has not already run.
        let error = unsafe { libloading::Library::new(path) }.err()?;
        Some(
            error
                .source()
                .map_or_else(|| error.to_string(), ToString::to_string),
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_configured_path_is_used_as_given() {
            let path = "/nonexistent/onnxruntime-1.23/libonnxruntime.so";
            assert_eq!(library_path(Some(path.into())), Path::new(path));
        }

        #[test]
        fn a_relative_path_is_resolved_beside_the_executable() {
            let exe = std::env::current_exe().unwrap();
            let name = exe.file_name().unwrap().to_os_string();
            assert_eq!(library_path(Some(name)), exe);
        }

        #[test]
        fn an_empty_path_counts_as_unset() {
            let path = library_path(Some(OsString::new()));
            assert_eq!(path.file_name(), Some(LIBRARY.as_ref()));
        }
    }
}
