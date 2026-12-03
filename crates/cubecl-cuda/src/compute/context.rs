use cubecl_common::backtrace::BackTrace;
use cubecl_cpp::formatter::format_cpp;
use cubecl_cpp::{cuda::arch::CudaArchitecture, shared::CompilationOptions};
use cubecl_runtime::{
    compiler::CompilationError,
    validation::{validate_cube_dim, validate_units},
};

use super::storage::gpu::GpuResource;
use crate::{CudaCompiler, compute::stream::Stream};
use crate::{
    CudaComputeKernel,
    install::{cccl_include_path, include_path},
};
use cubecl_core::{
    compilation_cache::CompilationCache,
    hash::{StableHash, StableHasher},
    server::ResourceLimitError,
    {ir::DeviceProperties, prelude::*},
};
use cubecl_runtime::timestamp_profiler::TimestampProfiler;
use cubecl_runtime::{compiler::CubeTask, logging::ServerLogger};
use cudarc::driver::DriverError;
use cudarc::driver::sys::CUfunc_st;
use cudarc::driver::sys::{CUctx_st, CUfunction_attribute, CUtensorMap};
use std::collections::HashMap;
use std::ffi::CString;
use std::ffi::c_char;
use std::str::FromStr;
use std::sync::Arc;
use std::{ffi::CStr, os::raw::c_void};

use cubecl_common::cache::CacheOption;

#[derive(Debug)]
pub(crate) struct CudaContext {
    pub host_upload_budget: cubecl_runtime::memory_management::upload::HostUploadBudget,
    pub context: *mut CUctx_st,
    pub module_names: HashMap<KernelId, CompiledKernel>,
    ptx_cache: Option<CompilationCache<StableHash, PtxCacheEntry>>,
    pub timestamps: TimestampProfiler,
    pub arch: CudaArchitecture,
    pub compilation_options: CompilationOptions,
    pub properties: DeviceProperties,
}

#[derive(Debug)]
pub struct CompiledKernel {
    cube_dim: CubeDim,
    shared_mem_bytes: usize,
    func: *mut CUfunc_st,
}

#[derive(Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq, Clone)]
pub struct PtxCacheEntry {
    entrypoint_name: String,
    shared_mem_bytes: usize,
    ptx: Vec<std::ffi::c_char>,
}

/// What a kernel's PTX is a function of: its source, the compile options
/// (the target architecture and include paths are among them), the toolkit
/// whose headers it includes, and the NVRTC and driver doing the compiling. A
/// change in any of them is another key.
///
/// The toolkit is identified by its manifest, so reuse assumes that an installed
/// toolkit does not change under an unchanged manifest: whoever edits its headers
/// in place deletes the cache. Without a manifest, or with a blank one, there is no
/// identity, and no key.
fn ptx_key(
    source: &str,
    options: &[&str],
    manifest: &std::path::Path,
) -> Result<Option<StableHash>, CompilationError> {
    let toolkit = match std::fs::read(manifest) {
        Ok(toolkit) if !toolkit.trim_ascii().is_empty() => toolkit,
        _ => {
            log::warn!("The PTX cache is bypassed, no readable toolkit manifest at {manifest:?}");
            return Ok(None);
        }
    };
    let (mut major, mut minor, mut driver) = (0, 0, 0);
    let generic = |reason: String| CompilationError::Generic {
        reason,
        backtrace: BackTrace::capture(),
    };
    // SAFETY: Both calls only write the integers they are handed.
    unsafe {
        cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor)
            .result()
            .map_err(|err| generic(format!("{err:?}")))?;
        cudarc::driver::sys::cuDriverGetVersion(&mut driver)
            .result()
            .map_err(|err| generic(format!("{err:?}")))?;
    }
    Ok(Some(StableHasher::hash_one(&(
        source, options, toolkit, major, minor, driver,
    ))))
}

impl CudaContext {
    pub fn new(
        compilation_options: CompilationOptions,
        properties: DeviceProperties,
        context: *mut CUctx_st,
        arch: CudaArchitecture,
    ) -> Self {
        Self {
            host_upload_budget: Default::default(),
            context,
            module_names: HashMap::new(),
            ptx_cache: {
                use cubecl_runtime::config::RuntimeConfig;
                let config = cubecl_runtime::config::CubeClRuntimeConfig::get();
                if let Some(cache) = &config.compilation.cache {
                    let root = cache.root();
                    Some(CompilationCache::new(
                        "ptx_by_source",
                        CacheOption::default().name("cuda").root(root),
                    ))
                } else {
                    None
                }
            },
            arch,
            timestamps: TimestampProfiler::default(),
            compilation_options,
            properties,
        }
    }

    /// Switches the current CUDA context to this context.
    pub fn unsafe_set_current(&self) -> Result<(), DriverError> {
        // SAFETY: `self.context` is a valid CUDA context obtained from `primary_ctx::retain`
        // during server initialization and remains valid for the server's lifetime.
        unsafe { cudarc::driver::result::ctx::set_current(self.context) }
    }

    pub fn compile_kernel(
        &mut self,
        kernel_id: &KernelId,
        kernel: Box<dyn CubeTask<CudaCompiler>>,
        mode: ExecutionMode,
        logger: Arc<ServerLogger>,
    ) -> Result<(), LaunchError> {
        log::trace!("Compiling kernel");

        validate_cube_dim(&self.properties, kernel_id)?;
        validate_units(&self.properties, kernel_id)?;

        let mut kernel_compiled = kernel.compile(
            &mut Default::default(),
            &self.compilation_options,
            mode,
            kernel.address_type(),
        )?;

        self.validate_shared(&kernel_compiled.repr)?;

        if logger.compilation_activated() {
            kernel_compiled.debug_info = Some(DebugInformation::new("cpp", kernel_id.clone()));

            if let Ok(formatted) = format_cpp(&kernel_compiled.source) {
                kernel_compiled.source = formatted;
            }
        }

        let cube_dim = kernel_compiled.cube_dim;
        let arch = if self.arch.version >= 90 {
            format!("--gpu-architecture=sm_{}a", self.arch)
        } else {
            format!("--gpu-architecture=sm_{}", self.arch)
        };

        let include_path = include_path();
        let include_option = format!("--include-path={}", include_path.to_str().unwrap());
        let cccl_include_path = cccl_include_path();
        let cccl_include_option = format!("--include-path={}", cccl_include_path.to_str().unwrap());
        let mut options = vec![arch.as_str(), include_option.as_str(), "-lineinfo"];
        if cccl_include_path.exists() {
            options.push(&cccl_include_option);
        }

        logger.log_compilation(&kernel_compiled);

        let repr = kernel_compiled.repr.unwrap();
        let shared_mem_bytes = repr.shared_memory_size();
        let hash = match &self.ptx_cache {
            Some(_) => ptx_key(
                &kernel_compiled.source,
                &options,
                &include_path.with_file_name("version.json"),
            )?,
            None => None,
        };
        let cached = hash.and_then(|hash| self.ptx_cache.as_ref()?.get(&hash).cloned());
        if let Some(entry) = cached
            && entry.entrypoint_name == kernel_compiled.entrypoint_name
            && entry.shared_mem_bytes == shared_mem_bytes
        {
            log::trace!("Using PTX cache");
            match self.load_ptx(
                entry.ptx,
                kernel_id.clone(),
                entry.entrypoint_name,
                cube_dim,
                shared_mem_bytes,
            ) {
                Ok(()) => return Ok(()),
                Err(err) => log::warn!("Recompiling, the cached PTX does not load: {err:?}"),
            }
        }

        // SAFETY: Calling NVRTC FFI to create, compile, and extract PTX from a program.
        // The `CString` source is null-terminated and outlives the program. On compilation
        // failure, the error log is retrieved and reported before returning.
        let ptx = unsafe {
            // I'd like to set the name to the kernel name, but keep getting UTF-8 errors so let's
            // leave it `None` for now
            let source = CString::from_str(&kernel_compiled.source).unwrap();
            let program =
                cudarc::nvrtc::result::create_program(source.as_c_str(), None).map_err(|err| {
                    CompilationError::Generic {
                        reason: format!("{err:?}"),
                        backtrace: BackTrace::capture(),
                    }
                })?;
            if cudarc::nvrtc::result::compile_program(program, &options).is_err() {
                let log_raw = cudarc::nvrtc::result::get_program_log(program).map_err(|err| {
                    CompilationError::Generic {
                        reason: format!("{err:?}"),
                        backtrace: BackTrace::capture(),
                    }
                })?;

                let log_ptr = log_raw.as_ptr();
                let log = CStr::from_ptr(log_ptr).to_str().unwrap();
                let mut message = "[Compilation Error] ".to_string();
                for line in log.split('\n') {
                    if !line.is_empty() {
                        message += format!("\n    {line}").as_str();
                    }
                }
                let source = kernel
                    .compile(
                        &mut Default::default(),
                        &self.compilation_options,
                        mode,
                        kernel.address_type(),
                    )?
                    .source;
                Err(CompilationError::Generic {
                    reason: format!("{message}\n[Source]  \n{source}"),
                    backtrace: BackTrace::capture(),
                })?;
            };
            cudarc::nvrtc::result::get_ptx(program).map_err(|err| CompilationError::Generic {
                reason: format!("{err:?}"),
                backtrace: BackTrace::capture(),
            })?
        };

        if let Some((cache, hash)) = self.ptx_cache.as_mut().zip(hash) {
            let result = cache.insert(
                hash,
                PtxCacheEntry {
                    entrypoint_name: kernel_compiled.entrypoint_name.clone(),
                    shared_mem_bytes,
                    ptx: ptx.clone(),
                },
            );
            if let Err(err) = result {
                log::warn!("Unable to save the ptx {err:?}");
            }
        }

        self.load_ptx(
            ptx,
            kernel_id.clone(),
            kernel_compiled.entrypoint_name,
            cube_dim,
            shared_mem_bytes,
        )?;
        Ok(())
    }

    fn load_ptx(
        &mut self,
        ptx: Vec<c_char>,
        kernel_id: KernelId,
        entrypoint_name: String,
        cube_dim: CubeDim,
        shared_mem_bytes: usize,
    ) -> Result<(), CompilationError> {
        let func_name = CString::new(entrypoint_name).unwrap();
        // SAFETY: `ptx` is a valid null-terminated PTX binary from NVRTC. `func_name` is a
        // null-terminated `CString` matching the kernel entry point in the compiled module.
        let func = unsafe {
            let module = cudarc::driver::result::module::load_data(ptx.as_ptr() as *const _)
                .map_err(|err| CompilationError::Generic {
                    reason: format!("Unable to load the PTX: {err:?}"),
                    backtrace: BackTrace::capture(),
                })?;

            cudarc::driver::result::module::get_function(module, func_name).map_err(|err| {
                CompilationError::Generic {
                    reason: format!("Unable to fetch the function from the module: {err:?}"),
                    backtrace: BackTrace::capture(),
                }
            })?
        };

        self.module_names.insert(
            kernel_id.clone(),
            CompiledKernel {
                cube_dim,
                shared_mem_bytes,
                func,
            },
        );

        Ok(())
    }

    pub fn execute_task(
        &mut self,
        stream: &mut Stream,
        kernel_id: KernelId,
        dispatch_count: (u32, u32, u32),
        tensor_maps: &[CUtensorMap],
        resources: &[GpuResource],
        const_info: Option<*mut c_void>,
    ) -> Result<(), LaunchError> {
        let mut bindings = tensor_maps
            .iter()
            .map(|map| map as *const _ as *mut c_void)
            .collect::<Vec<_>>();
        bindings.extend(resources.iter().map(|memory| memory.binding));
        bindings.extend(const_info);

        let kernel = self.module_names.get(&kernel_id).unwrap();
        let cube_dim = kernel.cube_dim;
        // SAFETY: `kernel.func` is a valid function handle from a loaded module.
        // `stream.sys` is a valid CUDA stream. `bindings` contains valid device pointers
        // for all kernel arguments. The dispatch and cube dimensions are validated by
        // the caller.
        unsafe {
            cudarc::driver::result::function::set_function_attribute(
                kernel.func,
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                kernel.shared_mem_bytes as i32,
            )
            .map_err(|err| LaunchError::Unknown {
                reason: format!("{err:?}"),
                backtrace: BackTrace::capture(),
            })?;
            cudarc::driver::result::launch_kernel(
                kernel.func,
                dispatch_count,
                (cube_dim.x, cube_dim.y, cube_dim.z),
                // Shared memory is collected into a single buffer, with each shared memory being
                // an offset pointer
                kernel.shared_mem_bytes as u32,
                stream.sys,
                &mut bindings,
            )
            .map_err(|err| LaunchError::Unknown {
                reason: format!("{err:?}"),
                backtrace: BackTrace::capture(),
            })?;
        };

        Ok(())
    }

    /// The module-side half of a kernel's launch parameters: the function
    /// handle, the cube dim and the dynamic shared memory size.
    ///
    /// A captured graph node holds these alongside the caller's bindings, and
    /// rewriting the node later has to hand all of them back -- CUDA has no
    /// "change only the arguments" call. They come from the loaded module
    /// rather than from the launch, so this is where they are reachable.
    pub fn kernel_launch_shape(
        &self,
        kernel_id: &KernelId,
    ) -> Option<(*mut CUfunc_st, (u32, u32, u32), u32)> {
        self.module_names.get(kernel_id).map(|k| {
            (
                k.func,
                (k.cube_dim.x, k.cube_dim.y, k.cube_dim.z),
                k.shared_mem_bytes as u32,
            )
        })
    }

    fn validate_shared(&self, repr: &Option<CudaComputeKernel>) -> Result<(), LaunchError> {
        let requested = repr.as_ref().map(|repr| repr.shared_memory_size());
        let max = self.properties.hardware.max_shared_memory_size;
        if let Some(requested) = requested
            && requested > max
        {
            Err(ResourceLimitError::SharedMemory {
                requested,
                max,
                backtrace: BackTrace::capture(),
            }
            .into())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ptx_key;

    #[test]
    fn a_ptx_key_is_its_source_options_and_toolkit() {
        let dir = std::env::temp_dir().join(format!("ptx-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = dir.join("version.json");
        let key = |source, options: &[&str]| ptx_key(source, options, &manifest).unwrap();

        assert!(key("a", &["-x", "-y"]).is_none(), "no manifest, no key");
        for blank in ["", " \n\t\r\n"] {
            std::fs::write(&manifest, blank).unwrap();
            assert!(key("a", &["-x", "-y"]).is_none(), "{blank:?}: no key");
        }

        std::fs::write(&manifest, "13.0").unwrap();
        let base = key("a", &["-x", "-y"]);
        assert!(base.is_some());
        assert_eq!(base, key("a", &["-x", "-y"]));
        let others = [
            key("b", &["-x", "-y"]),
            key("a", &["-x", "-z"]),
            key("a", &["-x"]),
            key("a", &["-x-y"]),
            key("a-x", &["-y"]),
        ];
        assert!(others.iter().all(|other| *other != base));

        std::fs::write(&manifest, "13.1").unwrap();
        assert_ne!(base, key("a", &["-x", "-y"]), "another toolkit, another key");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
