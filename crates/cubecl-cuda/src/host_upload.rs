//! Opt-in loading policy, installed before any CUDA server is constructed.
use std::num::NonZeroUsize;
use std::sync::Mutex;

#[derive(Default)]
struct Configuration {
    limit: Option<NonZeroUsize>,
    initialized: bool,
}

static CONFIGURATION: Mutex<Configuration> = Mutex::new(Configuration {
    limit: None,
    initialized: false,
});

/// Bound CubeCL-owned host upload copies during initial model loading.
///
/// This is independent of the CUDA device pool. Install once, before creating
/// any CUDA client, then call `client.finish_bounded_host_uploads()` after
/// loading to drain retained copies and restore ordinary asynchronous upload
/// submission. It cannot retrofit a device that may already have queued copies.
/// Input tensors/mappings, driver overhead and existing caches remain the
/// caller's budget. A batch larger than the limit is refused before copying.
/// Installation is not undone by a successful handoff or a failed model bind.
/// A new bounded model owner therefore needs a fresh process. Resident session
/// restarts over the already-bound model do not install a new policy.
pub fn configure_bounded_host_uploads(limit: NonZeroUsize) -> Result<(), std::io::Error> {
    let mut config = CONFIGURATION
        .lock()
        .map_err(|_| std::io::Error::other("host-upload configuration poisoned"))?;
    config.install(limit)
}

impl Configuration {
    fn install(&mut self, limit: NonZeroUsize) -> Result<(), std::io::Error> {
        if self.initialized || self.limit.is_some() {
            return Err(std::io::Error::other(
                "host-upload limit must be installed once before any CUDA client",
            ));
        }
        self.limit = Some(limit);
        Ok(())
    }

    fn initialize(&mut self) -> Option<NonZeroUsize> {
        self.initialized = true;
        self.limit
    }
}

pub(crate) fn initialize() -> Option<NonZeroUsize> {
    CONFIGURATION
        .lock()
        .expect("host-upload configuration poisoned")
        .initialize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_policy_stays_absent_and_cannot_be_enabled_after_a_client() {
        let mut config = Configuration::default();
        assert_eq!(config.initialize(), None);
        assert!(config.install(64.try_into().unwrap()).is_err());
    }

    #[test]
    fn provisioned_policy_is_visible_before_clients_and_cannot_be_replaced() {
        let mut config = Configuration::default();
        let limit = 64.try_into().unwrap();
        config.install(limit).unwrap();
        assert!(config.install(limit).is_err());
        assert_eq!(config.initialize(), Some(limit));
        assert_eq!(config.initialize(), Some(limit));
    }
}
