mod dummy;

use crate::dummy::{DummyDevice, DummyElementwiseAddition, test_client};

use cubecl_runtime::server::CubeCount;
use cubecl_runtime::server::KernelArguments;
use cubecl_runtime::{local_tuner, tune::LocalTuner};
use dummy::*;

#[test]
fn unprovisioned_create_submits_while_the_server_is_busy() {
    use cubecl_common::device::{Device, DeviceId};
    use cubecl_common::device_handle::DeviceHandle;
    use cubecl_runtime::client::ComputeClient;
    use std::sync::mpsc;
    use std::time::Duration;

    // A separate real runtime server keeps this deliberate stall independent
    // of other integration tests. No GPU backend or upload policy is present.
    #[derive(Clone, Debug, Default)]
    struct AsyncDevice;
    impl Device for AsyncDevice {
        fn from_id(_: DeviceId) -> Self { Self }
        fn to_id(&self) -> DeviceId { DeviceId { type_id: 0, index_id: 71 } }
    }
    let client = ComputeClient::<DummyRuntime>::load(&AsyncDevice);
    let server = DeviceHandle::<DummyServer>::new(AsyncDevice.to_id());
    let (busy_tx, busy_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let blocker = std::thread::spawn(move || {
        server.submit_blocking(move |_| {
            busy_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        }).unwrap();
    });
    busy_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let producer_client = client.clone();
    let (submitted_tx, submitted_rx) = mpsc::channel();
    let producer = std::thread::spawn(move || {
        let sliced = producer_client.create_from_slice(&[1, 2, 3]);
        let owned = producer_client.create(cubecl_common::bytes::Bytes::from_elems(vec![4u8, 5, 6]));
        submitted_tx.send((sliced, owned)).unwrap();
    });
    // Capture the observation before releasing the server. Always release
    // before assertions/join, including if a future regression blocks create.
    let early = submitted_rx.recv_timeout(Duration::from_secs(2));
    release_tx.send(()).unwrap();
    blocker.join().unwrap();
    producer.join().unwrap();
    let (sliced, owned) = early.expect("unprovisioned create waited for unrelated server work");
    assert_eq!(&*client.read_one(sliced).unwrap(), &[1, 2, 3]);
    assert_eq!(&*client.read_one(owned).unwrap(), &[4, 5, 6]);
}

#[test_log::test]
fn created_resource_is_the_same_when_read() {
    let client = test_client(&DummyDevice);
    let resource = Vec::from([0, 1, 2]);
    let resource_description = client.create_from_slice(&resource);

    let obtained_resource = client.read_one(resource_description).unwrap().to_vec();

    assert_eq!(resource, obtained_resource)
}

#[test_log::test]
fn empty_allocates_memory() {
    let client = test_client(&DummyDevice);
    let size = 4;
    let resource_description = client.empty(size);
    let empty_resource = client.read_one(resource_description).unwrap();

    assert_eq!(empty_resource.len(), 4);
}

#[test_log::test]
fn execute_elementwise_addition() {
    let client = test_client(&DummyDevice);
    let lhs = client.create_from_slice(&[0, 1, 2]);
    let rhs = client.create_from_slice(&[4, 4, 4]);
    let out = client.empty(3);

    client.launch(
        Box::new(KernelTask::new(DummyElementwiseAddition)),
        CubeCount::Static(1, 1, 1),
        KernelArguments::new().with_buffers(vec![
            lhs.binding(),
            rhs.binding(),
            out.clone().binding(),
        ]),
    );

    let obtained_resource = client.read_one(out).unwrap().to_vec();

    assert_eq!(obtained_resource, Vec::from([4, 5, 6]))
}

#[test_log::test]
#[cfg(feature = "std")]
fn autotune_basic_addition_execution() {
    static TUNER: LocalTuner<String, String> = local_tuner!("autotune_basic_addition_execution");

    let client = test_client(&DummyDevice);

    let lhs = client.create_from_slice(&[0, 1, 2]);
    let rhs = client.create_from_slice(&[4, 4, 4]);
    let out = client.empty(3);
    let handles = vec![lhs, rhs, out.clone()];

    let test_set = TUNER.init(|| {
        let client = test_client(&DummyDevice);
        let shapes = vec![vec![1, 3], vec![1, 3], vec![1, 3]];
        dummy::addition_set(client, shapes)
    });
    TUNER.execute(&"test".to_string(), &client, test_set, handles);

    let obtained_resource = client.read_one(out).unwrap().to_vec();

    // If slow kernel was selected it would output [0, 1, 2]
    assert_eq!(obtained_resource, Vec::from([4, 5, 6]));
}

#[test_log::test]
#[cfg(feature = "std")]
fn autotune_basic_multiplication_execution() {
    static TUNER: LocalTuner<String, String> =
        local_tuner!("autotune_basic_multiplication_execution");

    let client = test_client(&DummyDevice);

    let lhs = client.create_from_slice(&[0, 1, 2]);
    let rhs = client.create_from_slice(&[4, 4, 4]);
    let out = client.empty(3);
    let handles = vec![lhs, rhs, out.clone()];

    let test_set = TUNER.init(|| {
        let client = test_client(&DummyDevice);
        let shapes = vec![vec![1, 3], vec![1, 3], vec![1, 3]];
        dummy::multiplication_set(client, shapes)
    });
    TUNER.execute(&"test".to_string(), &client, test_set, handles);

    let obtained_resource = client.read_one(out).unwrap().to_vec();

    // If slow kernel was selected it would output [0, 1, 2]
    assert_eq!(obtained_resource, Vec::from([0, 4, 8]));
}
