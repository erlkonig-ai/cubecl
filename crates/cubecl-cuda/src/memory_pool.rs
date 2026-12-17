//! An optional cap on CubeCL's CUDA allocations in a dedicated process.
//! The cap covers only the driver's stream-ordered allocation pool.
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use cudarc::driver::{DriverError, result, sys};

static POOL_OWNER: Mutex<()> = Mutex::new(());
pub(crate) static REQUIRE_ASYNC: AtomicBool = AtomicBool::new(false);

/// A bounded CUDA pool for device zero. Install before constructing any
/// CubeCL device and keep it through the last tensor allocated from it.
///
/// Installing also retains device zero's primary context and holds it until
/// drop, so a dedicated owner has its CUDA context before any large host work
/// (mapping and reading weights) instead of creating it at the first CubeCL
/// client, when page cache may have taken the room it needs. CubeCL's client
/// retains the same context; the references nest.
pub struct BoundedDevicePool {
    device: sys::CUdevice,
    pool: sys::CUmemoryPool,
    previous: sys::CUmemoryPool,
    _owner: MutexGuard<'static, ()>,
    // Declared after the pool handles: released once `drop` has put the
    // earlier pool back, and on every early return from `install`.
    _context: PrimaryContext,
}

struct PrimaryContext(sys::CUdevice);

impl PrimaryContext {
    fn retain(device: sys::CUdevice) -> Result<Self, DriverError> {
        // On GB10 a first retain can report OOM while an immediate second
        // succeeds. Retry only that call, before we own a reference or pool.
        // SAFETY: the driver returned this device. Drop balances one success.
        let retain = || unsafe { result::primary_ctx::retain(device) };
        match retain() {
            Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) => retain(),
            result => result,
        }?;
        Ok(Self(device))
    }
}

impl Drop for PrimaryContext {
    fn drop(&mut self) {
        let _ = unsafe { result::primary_ctx::release(self.0) };
    }
}

#[cfg(cuda_12020)]
#[derive(Debug)]
struct InstallError(&'static str, DriverError);

#[cfg(cuda_12020)]
impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} failed while installing the CUDA pool", self.0)
    }
}

#[cfg(cuda_12020)]
impl std::error::Error for InstallError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.1)
    }
}

impl BoundedDevicePool {
    #[cfg(not(cuda_12020))]
    pub fn install(_limit: NonZeroU64) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "a bounded CUDA pool requires the maxSize property introduced in CUDA 12.2",
        )
        .into())
    }

    #[cfg(cuda_12020)]
    pub fn install(limit: NonZeroU64) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let owner = POOL_OWNER
            .try_lock()
            .map_err(|_| std::io::Error::other("a bounded CUDA pool is already active"))?;
        result::init().map_err(|e| InstallError("cuInit", e))?;
        let device = result::device::get(0).map_err(|e| InstallError("cuDeviceGet", e))?;
        let context = PrimaryContext::retain(device)
            .map_err(|e| InstallError("cuDevicePrimaryCtxRetain", e))?;
        // CUDA requires the reserved bytes and unspecified fields to be zero.
        let mut props: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
        props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        #[cfg(cuda_13020)]
        {
            props.location.__bindgen_anon_1.id = device;
        }
        #[cfg(not(cuda_13020))]
        {
            props.location.id = device;
        }
        props.maxSize = usize::try_from(limit.get())?;
        // The driver returned this device and created both pool handles.
        let previous = unsafe { result::device::get_mem_pool(device) }
            .map_err(|e| InstallError("cuDeviceGetMemPool", e))?;
        let pool = unsafe { result::mem_pool::create(&props) }
            .map_err(|e| InstallError("cuMemPoolCreate", e))?;
        if let Err(error) = unsafe { result::device::set_mem_pool(device, pool) } {
            let _ = unsafe { result::mem_pool::destroy(pool) };
            return Err(InstallError("cuDeviceSetMemPool", error).into());
        }
        REQUIRE_ASYNC.store(true, Ordering::Release);
        Ok(Self {
            device,
            pool,
            previous,
            _owner: owner,
            _context: context,
        })
    }

    /// The driver's high-water mark for bytes reserved by this pool.
    pub fn reserved_peak(&self) -> Result<u64, DriverError> {
        let mut peak = 0u64;
        // The reserved high-water attribute is a u64 written by the driver.
        unsafe {
            result::mem_pool::get_attribute(
                self.pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
                (&mut peak as *mut u64).cast(),
            )?;
        }
        Ok(peak)
    }
}

impl Drop for BoundedDevicePool {
    fn drop(&mut self) {
        // Preserve the strict allocation path if CUDA could not restore the
        // earlier pool. A failed cleanup must never re-enable fallbacks.
        if unsafe { result::device::set_mem_pool(self.device, self.previous) }.is_ok() {
            REQUIRE_ASYNC.store(false, Ordering::Release);
            let _ = unsafe { result::mem_pool::destroy(self.pool) };
        }
    }
}
