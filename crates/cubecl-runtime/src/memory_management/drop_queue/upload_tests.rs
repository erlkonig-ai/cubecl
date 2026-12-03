use super::{Fence, FlushingPolicy, PendingDropQueue};
use crate::client::copied;
use crate::memory_management::upload::{HostUploadBudget, copied_capacity, error};
use crate::server::ServerError;
use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle};
use cubecl_common::device_handle::DeviceHandle;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Default)]
struct Completion {
    // (first fence reached, permit completion, inject failure)
    state: Mutex<(bool, bool, bool)>,
    changed: Condvar,
    copies: AtomicUsize,
}

struct DelayedFence(Arc<Completion>);
impl Fence for DelayedFence {
    fn sync(self) -> Result<(), ServerError> {
        let mut state = self.0.state.lock().unwrap();
        state.0 = true;
        self.0.changed.notify_all();
        while !state.1 {
            state = self.0.changed.wait(state).unwrap();
        }
        if state.2 {
            Err(error("injected completion failure"))
        } else {
            Ok(())
        }
    }
}

struct UploadService {
    completion: Arc<Completion>,
    queue: PendingDropQueue<DelayedFence>,
    budget: HostUploadBudget,
}
impl DeviceService for UploadService {
    fn init(_: DeviceId) -> Self {
        let mut budget = HostUploadBudget::default();
        budget.begin(64.try_into().unwrap()).unwrap();
        Self {
            completion: Arc::default(),
            queue: PendingDropQueue::new(FlushingPolicy {
                max_bytes_count: 64,
                max_bytes_size: 64,
            }),
            budget,
        }
    }
    fn utilities(&self) -> ServerUtilitiesHandle {
        self.completion.clone()
    }
}
impl UploadService {
    fn upload(&mut self, input: &[u8]) -> Result<(), ServerError> {
        self.budget.admit(copied_capacity(input.len())?)?;
        let data = copied(input);
        self.completion.copies.fetch_add(1, Ordering::SeqCst);
        self.queue.push(data);
        let completion = &self.completion;
        let result = self
            .queue
            .flush(|| DelayedFence(completion.clone()))
            .and_then(|()| self.queue.flush(|| DelayedFence(completion.clone())));
        if result.is_err() {
            self.budget.fail();
        }
        result
    }
}

#[test]
fn upload_only_queue_needs_two_rotations_not_sync_or_a_threshold_hint() {
    let completion = Arc::new(Completion::default());
    *completion.state.lock().unwrap() = (false, true, false);
    let mut queue = PendingDropQueue::new(FlushingPolicy {
        max_bytes_count: 1,
        max_bytes_size: 64,
    });
    for _ in 0..4 {
        queue.push(copied(&[0; 64]));
    }
    assert!(queue.should_flush()); // A hint does not execute itself during weight loading.
    assert_eq!(
        queue.staged.iter().map(|b| b.capacity()).sum::<usize>(),
        256
    );
    queue.flush(|| DelayedFence(completion.clone())).unwrap();
    assert_eq!(
        queue.pending.iter().map(|b| b.capacity()).sum::<usize>(),
        256
    );
    assert!(queue.staged.is_empty());
    queue.flush(|| DelayedFence(completion.clone())).unwrap();
    assert!(queue.pending.is_empty() && queue.staged.is_empty());
}

#[test]
fn delayed_completion_blocks_producer_copies_and_drains_without_a_kernel() {
    let handle = DeviceHandle::<UploadService>::new(DeviceId {
        type_id: 246,
        index_id: 1,
    });
    let completion = handle.utilities().downcast::<Completion>().unwrap();
    let first = handle.clone();
    let first = std::thread::spawn(move || {
        first
            .submit_blocking(|server| server.upload(&[1; 64]))
            .unwrap()
            .unwrap();
    });
    {
        let mut state = completion.state.lock().unwrap();
        while !state.0 {
            state = completion.changed.wait(state).unwrap();
        }
    }
    // The backend owns the first copy and is waiting for its actual fence.
    // Later borrowed submissions cannot make owned copies in the producer queue.
    let started = Arc::new(std::sync::Barrier::new(4));
    let rest: std::vec::Vec<_> = (0..3)
        .map(|_| {
            let handle = handle.clone();
            let started = started.clone();
            std::thread::spawn(move || {
                started.wait();
                handle
                    .submit_blocking(|server| server.upload(&[2; 64]))
                    .unwrap()
                    .unwrap();
            })
        })
        .collect();
    started.wait();
    assert_eq!(completion.copies.load(Ordering::SeqCst), 1);
    {
        let mut state = completion.state.lock().unwrap();
        state.1 = true;
        completion.changed.notify_all();
    }
    first.join().unwrap();
    for thread in rest {
        thread.join().unwrap();
    }
    handle
        .submit_blocking(|server| {
            assert!(server.queue.pending.is_empty() && server.queue.staged.is_empty());
            assert_eq!(server.budget.finish().unwrap(), 64);
        })
        .unwrap();
    assert_eq!(completion.copies.load(Ordering::SeqCst), 4);
}

#[test]
fn oversize_and_overflow_refuse_before_copy_or_fence_wait() {
    let mut server = UploadService::init(DeviceId {
        type_id: 246,
        index_id: 2,
    });
    assert!(server.upload(&[0; 65]).is_err());
    assert!(copied_capacity(usize::MAX).is_err());
    assert_eq!(server.completion.copies.load(Ordering::SeqCst), 0);
    assert!(server.queue.staged.is_empty() && server.queue.pending.is_empty());
    assert!(!server.completion.state.lock().unwrap().0);
    assert_eq!(server.budget.finish().unwrap(), 0);
}

#[test]
fn failed_completion_retains_source_and_refuses_the_next_copy() {
    let mut server = UploadService::init(DeviceId {
        type_id: 246,
        index_id: 3,
    });
    *server.completion.state.lock().unwrap() = (false, true, true);
    assert!(server.upload(&[0; 64]).is_err());
    assert_eq!(
        server
            .queue
            .pending
            .iter()
            .map(|b| b.capacity())
            .sum::<usize>(),
        64
    );
    assert!(server.upload(&[0; 1]).is_err());
    assert_eq!(server.completion.copies.load(Ordering::SeqCst), 1);
    assert!(server.budget.finish().is_err());
}
