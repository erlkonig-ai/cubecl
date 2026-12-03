//! Admission for an explicitly bounded, synchronous host-upload phase.
//!
//! The producer must submit borrowed input and call `admit` on the server
//! before creating an owned copy. The server drains each upload before it
//! accepts another one. This is separate from the device allocator's limit.
use alloc::format;
use core::num::NonZeroUsize;
use cubecl_common::backtrace::BackTrace;

use crate::server::ServerError;

/// A server-owned limit for the allocations retained by one upload batch.
#[derive(Debug, Default)]
pub struct HostUploadBudget {
    limit: Option<NonZeroUsize>,
    failed: bool,
    peak: usize,
}

impl HostUploadBudget {
    /// Begin after draining all previously submitted host uploads.
    pub fn begin(&mut self, limit: NonZeroUsize) -> Result<(), ServerError> {
        if self.limit.is_some() || self.failed {
            return Err(error("host-upload scope is already active or failed"));
        }
        self.limit = Some(limit);
        self.peak = 0;
        Ok(())
    }

    /// Whether this server is in the bounded phase.
    pub fn is_active(&self) -> bool {
        self.limit.is_some()
    }

    /// Check the full batch's allocation capacities before allocating/copying.
    /// Oversize is a refusal, never a wait for capacity that cannot arrive.
    pub fn admit(&mut self, bytes: usize) -> Result<(), ServerError> {
        if self.failed {
            return Err(error(
                "host-upload completion failed; no further upload is admitted",
            ));
        }
        if let Some(limit) = self.limit {
            if bytes > limit.get() {
                return Err(error(&format!(
                    "host upload needs {bytes} owned bytes, exceeds limit {}",
                    limit.get()
                )));
            }
            self.peak = self.peak.max(bytes);
        }
        Ok(())
    }

    /// A failed fence or upload cannot justify freeing its source buffers.
    pub fn fail(&mut self) {
        self.failed = true;
    }

    /// Finish only after draining all host uploads; report admitted peak bytes.
    pub fn finish(&mut self) -> Result<usize, ServerError> {
        if self.failed || self.limit.is_none() {
            return Err(error("host-upload scope did not complete successfully"));
        }
        self.limit = None;
        Ok(self.peak)
    }
}

/// Allocation capacity of a fresh aligned copy made from a borrowed slice.
pub fn copied_capacity(len: usize) -> Result<usize, ServerError> {
    let align = core::mem::align_of::<u128>();
    len.checked_add(align - 1)
        .map(|n| n / align * align)
        .ok_or_else(|| error("host-upload allocation size overflow"))
}

/// Make a host-upload error without exposing source data.
pub fn error(reason: &str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: BackTrace::capture(),
    }
}
