import ctypes
import gc
import os
import pickle
import queue
import threading
from types import SimpleNamespace

from multiprocessing import shared_memory
from multiprocessing.connection import AuthenticationError, Client

import grpc
import numpy as np
import pytest
from tritonclient.grpc import service_pb2, service_pb2_grpc

from deepbriq_triton_compat_server import __version__
from deepbriq_triton_compat_server.request_service import (
    TritonRequestService,
    TritonRequestServiceDiscovery,
    get_discovered_request_service_credentials,
    get_process_request_context,
    reject_process_request,
    resolve_process_request,
)
from deepbriq_triton_compat_server.runtime import (
    CudaSharedMemoryRegion,
    ParsedInferRequest,
    PendingRequestContext,
    PreparedInferResponse,
    PreparedOutputTensor,
    RequestedOutput,
    SharedMemoryTensor,
    SystemSharedMemoryRegion,
    TritonServerState,
    _normalize_cuda_ipc_handle,
    build_empty_outputs,
    decode_triton_bytes_tensor,
    encode_triton_bytes_tensor,
    extract_parameter_value,
    get_server_state,
    tensor_from_input,
    tensor_to_numpy,
)
from deepbriq_triton_compat_server.grpc_server import (
    TritonCompatGrpcServer,
    _TritonInferenceServicer,
    _build_model_infer_response,
    load_model_metadata_from_repository,
    _normalize_tensor_metadata,
    _wait_for_pending_request,
)


class _RequestContext:
    def __init__(self, active, remaining):
        self._active = active
        self._remaining = remaining

    def is_active(self):
        return self._active

    def time_remaining(self):
        return self._remaining


class _RequestAborted(Exception):
    pass


class _AbortingRequestContext(_RequestContext):
    def abort(self, status, details):
        self.status = status
        self.details = details
        raise _RequestAborted


class _Closeable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_server_constructor_rejects_an_unbound_grpc_port(monkeypatch):
    class _UnboundServer:
        def __init__(self):
            self.started = False

        def add_insecure_port(self, address):
            return 0

        def start(self):
            self.started = True

    grpc_server = _UnboundServer()
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.grpc_server.grpc.server",
        lambda executor, options: grpc_server,
    )
    monkeypatch.setattr(
        "tritonclient.grpc.service_pb2_grpc."
        "add_GRPCInferenceServiceServicer_to_server",
        lambda servicer, server: None,
    )

    with pytest.raises(RuntimeError, match="127.0.0.1:8001"):
        TritonCompatGrpcServer("unbound-server-test", bind_address="127.0.0.1:8001")

    assert not grpc_server.started


def test_server_constructor_rejects_insecure_non_loopback_bind():
    with pytest.raises(ValueError, match="TLS credentials"):
        TritonCompatGrpcServer("public-server-test", bind_address="0.0.0.0:8001")


def test_server_constructor_allows_explicit_insecure_non_loopback_bind():
    server = TritonCompatGrpcServer(
        "explicit-insecure-server-test",
        bind_address="0.0.0.0:0",
        allow_insecure_non_loopback=True,
    )

    assert server.stop().wait(2)


def test_system_shared_memory_register_requires_principal_resolver():
    servicer = _TritonInferenceServicer(
        "shared-memory-auth-required-test", None, "", "python", [], []
    )
    context = _AbortingRequestContext(True, None)
    request = service_pb2.SystemSharedMemoryRegisterRequest(
        name="input", key="missing", offset=0, byte_size=4
    )

    with pytest.raises(_RequestAborted):
        servicer.SystemSharedMemoryRegister(request, context)

    assert context.status == grpc.StatusCode.PERMISSION_DENIED


@pytest.mark.parametrize(
    "resolver",
    [lambda context: "", lambda context: (_ for _ in ()).throw(ValueError())],
)
def test_system_shared_memory_register_rejects_invalid_principal(resolver):
    servicer = _TritonInferenceServicer(
        "shared-memory-invalid-principal-test",
        None,
        "",
        "python",
        [],
        [],
        shared_memory_principal_resolver=resolver,
    )
    context = _AbortingRequestContext(True, None)
    request = service_pb2.SystemSharedMemoryRegisterRequest(
        name="input", key="missing", offset=0, byte_size=4
    )

    with pytest.raises(_RequestAborted):
        servicer.SystemSharedMemoryRegister(request, context)

    assert context.status == grpc.StatusCode.UNAUTHENTICATED


def test_model_infer_rejects_input_that_does_not_match_model_signature():
    servicer = _TritonInferenceServicer(
        "invalid-input-signature-test", "model", "", "python",
        [{"name": "INPUT", "datatype": "FP32", "shape": [2]}], [],
    )
    request = service_pb2.ModelInferRequest(model_name="model")
    input_tensor = request.inputs.add()
    input_tensor.name = "WRONG"
    input_tensor.datatype = "FP32"
    input_tensor.shape.extend([2])
    request.raw_input_contents.append(np.asarray([1.0, 2.0], dtype=np.float32).tobytes())

    with pytest.raises(ValueError, match="Unexpected input tensor"):
        servicer._parse_model_infer_request(request)


def test_model_infer_reads_raw_inputs_after_a_shared_memory_input():
    # tritonclient adds a raw_input_contents entry only for inputs that carry their data:
    # A comes from shared memory and has no entry, so B's data is the first entry.
    servicer = _TritonInferenceServicer("mixed-inputs-test", "model", "", "python", [], [])
    client_memory = shared_memory.SharedMemory(create=True, size=4)
    client_memory.buf[:4] = np.asarray([7.0], dtype=np.float32).tobytes()
    request = service_pb2.ModelInferRequest(model_name="model")
    for name in ("A", "B"):
        input_tensor = request.inputs.add()
        input_tensor.name = name
        input_tensor.datatype = "FP32"
        input_tensor.shape.extend([1])
    request.inputs[0].parameters["shared_memory_region"].string_param = "region"
    request.inputs[0].parameters["shared_memory_byte_size"].int64_param = 4
    request.raw_input_contents.append(np.asarray([42.0], dtype=np.float32).tobytes())

    try:
        servicer.state.register_region("client", "region", client_memory.name, 0, 4)
        parsed = servicer._parse_model_infer_request(request, "client")
    finally:
        servicer.state.close()
        client_memory.close()
        client_memory.unlink()

    assert parsed.inputs["A"].tolist() == [7.0]
    assert parsed.inputs["B"].tolist() == [42.0]


@pytest.mark.parametrize(
    "shape, payload_bytes, error",
    [
        ([-1], 16, "negative dimension"),
        ([2], 16, "byte size"),
        ([3], 14, "byte size"),
    ],
    ids=["negative-dimension", "extra-values", "short-payload"],
)
def test_model_infer_rejects_shapes_that_do_not_match_the_data(shape, payload_bytes, error):
    # The model accepts any length; the request must still name its own length, and
    # the data must have exactly the size that the shape and datatype give.
    servicer = _TritonInferenceServicer(
        "shape-check-test", "model", "", "python",
        [{"name": "X", "datatype": "FP32", "shape": [-1]}], [],
    )
    request = service_pb2.ModelInferRequest(model_name="model")
    request.inputs.add(name="X", datatype="FP32", shape=shape)
    request.raw_input_contents.append(np.arange(4, dtype=np.float32).tobytes()[:payload_bytes])

    with pytest.raises(ValueError, match=error):
        servicer._parse_model_infer_request(request)


def test_model_infer_rejects_duplicate_requested_outputs():
    servicer = _TritonInferenceServicer(
        "duplicate-output-test", "model", "", "python", [],
        [{"name": "OUTPUT", "datatype": "FP32", "shape": [2]}],
    )
    request = service_pb2.ModelInferRequest(model_name="model")
    input_tensor = request.inputs.add()
    input_tensor.name = "INPUT"
    input_tensor.datatype = "FP32"
    input_tensor.shape.extend([1])
    request.raw_input_contents.append(np.asarray([1.0], dtype=np.float32).tobytes())
    for _ in range(2):
        request.outputs.add().name = "OUTPUT"

    with pytest.raises(ValueError, match="Duplicate requested output"):
        servicer._parse_model_infer_request(request)


def test_server_stop_closes_runtime_resources_and_removes_state():
    state_name = "server-stop-test"
    server = TritonCompatGrpcServer(state_name, bind_address="[::1]:0")
    credentials = server.state.start_request_service()
    server.state.start_request_service_discovery()
    system_region = _Closeable()
    cuda_region = _Closeable()
    server.state._regions["test"] = {"system": system_region}
    server.state._cuda_regions["test"] = {"cuda": cuda_region}

    assert server.stop().wait(2)

    assert system_region.closed
    assert cuda_region.closed
    assert not os.path.exists(credentials.address)
    assert get_discovered_request_service_credentials(state_name) is None
    assert get_server_state(state_name) is not server.state


def test_wait_for_pending_request_stops_for_cancelled_or_expired_rpc():
    pending = type("Pending", (), {"done": threading.Event()})()

    assert (
        _wait_for_pending_request(pending, _RequestContext(False, None))
        == grpc.StatusCode.CANCELLED
    )
    assert (
        _wait_for_pending_request(pending, _RequestContext(True, 0))
        == grpc.StatusCode.DEADLINE_EXCEEDED
    )
    assert (
        _wait_for_pending_request(pending, _RequestContext(True, None), 0)
        == grpc.StatusCode.DEADLINE_EXCEEDED
    )


def test_cancel_pending_removes_state_and_dequeue_skips_request():
    state = TritonServerState("cancel-pending-test")
    pending = state.enqueue(
        ParsedInferRequest(
            request_id="request",
            model_name="model",
            model_version="",
            inputs={},
            input_datatypes={},
            requested_outputs=[],
        )
    )

    state.cancel_pending(pending.source_id)

    with pytest.raises(KeyError):
        state.get_pending(pending.source_id)
    with pytest.raises(queue.Empty):
        state.dequeue(timeout=0.01)


def test_pending_queue_retains_only_source_ids_after_cancellation():
    state = TritonServerState("cancelled-queue-id-test")
    pending = state.enqueue(
        ParsedInferRequest(
            request_id="request",
            model_name="model",
            model_version="",
            inputs={"large": np.zeros(1024, dtype=np.uint8)},
            input_datatypes={"large": "UINT8"},
            requested_outputs=[],
        )
    )

    state.cancel_pending(pending.source_id)

    assert state._queue.get_nowait() == pending.source_id
    assert state.resolve(pending.source_id, SimpleNamespace()) is False
    assert state.reject(pending.source_id, RuntimeError("late")) is False


def test_state_rejects_requests_when_pending_limit_is_reached():
    state = TritonServerState("pending-limit-test", max_pending_requests=1)
    request = ParsedInferRequest(
        request_id="request",
        model_name="model",
        model_version="",
        inputs={},
        input_datatypes={},
        requested_outputs=[],
    )
    state.enqueue(request)

    with pytest.raises(RuntimeError, match="Too many pending"):
        state.enqueue(request)


def test_model_infer_cancellation_discards_pending_request():
    servicer = _TritonInferenceServicer(
        "cancelled-model-infer-test", None, "", "python", [], []
    )
    servicer._parse_model_infer_request = lambda request, principal=None: ParsedInferRequest(
        request_id="request",
        model_name="model",
        model_version="",
        inputs={},
        input_datatypes={},
        requested_outputs=[],
    )
    servicer.state.set_sink_ready(True)
    context = _AbortingRequestContext(False, None)

    with pytest.raises(_RequestAborted):
        servicer.ModelInfer(object(), context)

    assert context.status == grpc.StatusCode.CANCELLED
    with pytest.raises(KeyError):
        servicer.state.get_pending(1)
    with pytest.raises(queue.Empty):
        servicer.state.dequeue(timeout=0.01)


def test_model_infer_rejects_requests_when_sink_is_not_ready():
    servicer = _TritonInferenceServicer(
        "not-ready-model-infer-test", None, "", "python", [], []
    )
    servicer._parse_model_infer_request = lambda request, principal=None: ParsedInferRequest(
        request_id="request",
        model_name="model",
        model_version="",
        inputs={},
        input_datatypes={},
        requested_outputs=[],
    )
    context = _AbortingRequestContext(True, None)

    with pytest.raises(_RequestAborted):
        servicer.ModelInfer(object(), context)

    assert context.status == grpc.StatusCode.UNAVAILABLE
    with pytest.raises(queue.Empty):
        servicer.state.dequeue(timeout=0.01)


def test_model_infer_resolves_request_and_preserves_request_parameters():
    servicer = _TritonInferenceServicer(
        "resolved-model-infer-test",
        "model",
        "1",
        "python",
        [{"name": "INPUT", "datatype": "FP32", "shape": [2]}],
        [{"name": "OUTPUT", "datatype": "FP32", "shape": [2]}],
    )
    request = service_pb2.ModelInferRequest(
        model_name="model", model_version="1", id="request-1"
    )
    request.parameters["enabled"].bool_param = False
    input_tensor = request.inputs.add()
    input_tensor.name = "INPUT"
    input_tensor.datatype = "FP32"
    input_tensor.shape.extend([2])
    request.raw_input_contents.append(np.asarray([1.5, 2.5], dtype=np.float32).tobytes())
    request.outputs.add().name = "OUTPUT"
    observed_requests = []
    servicer.state.set_sink_ready(True)

    def resolve_request():
        pending = servicer.state.dequeue(timeout=1)
        observed_requests.append(pending.request)
        servicer.state.resolve(
            pending.source_id,
            PreparedInferResponse(
                model_name="model",
                model_version="1",
                request_id="request-1",
                outputs=[
                    PreparedOutputTensor(
                        "OUTPUT", np.asarray([3.0, 4.0], dtype=np.float32), "FP32"
                    )
                ],
            ),
        )

    resolver = threading.Thread(target=resolve_request)
    resolver.start()
    response = servicer.ModelInfer(request, _RequestContext(True, None))
    resolver.join(timeout=1)

    assert not resolver.is_alive()
    assert observed_requests[0].parameters == {"enabled": False}
    assert np.allclose(
        np.frombuffer(response.raw_output_contents[0], dtype=np.float32), [3.0, 4.0]
    )


def test_model_infer_reports_invalid_requests():
    servicer = _TritonInferenceServicer(
        "invalid-model-infer-test", "expected", "", "python", [], []
    )
    context = _AbortingRequestContext(True, None)

    with pytest.raises(_RequestAborted):
        servicer.ModelInfer(
            service_pb2.ModelInferRequest(model_name="unexpected"), context
        )

    assert context.status == grpc.StatusCode.INVALID_ARGUMENT
    assert "Unexpected model_name" in context.details


def test_servicer_reports_metadata_readiness_and_unsupported_methods():
    servicer = _TritonInferenceServicer(
        "metadata-servicer-test",
        "model",
        "2",
        "python",
        [{"name": "INPUT", "datatype": "FP32", "shape": [1, 2]}],
        [{"name": "OUTPUT", "datatype": "BYTES", "shape": [1]}],
    )

    assert servicer.ServerLive(None, None).live
    assert not servicer.ServerReady(None, None).ready
    servicer.state.set_sink_ready(True)
    assert servicer.ServerReady(None, None).ready
    assert servicer.ServerMetadata(None, None).name == "deepbriq-triton-compat-server"
    assert servicer.ServerMetadata(None, None).version == __version__
    assert servicer.ModelReady(
        service_pb2.ModelReadyRequest(name="model", version="2"), None
    ).ready
    assert not servicer.ModelReady(
        service_pb2.ModelReadyRequest(name="other", version="2"), None
    ).ready

    metadata = servicer.ModelMetadata(
        service_pb2.ModelMetadataRequest(name="model", version="2"), None
    )
    assert metadata.name == "model"
    assert metadata.platform == "python"
    assert list(metadata.versions) == ["2"]
    assert [(item.name, item.datatype, list(item.shape)) for item in metadata.inputs] == [
        ("INPUT", "FP32", [1, 2])
    ]
    assert [(item.name, item.datatype, list(item.shape)) for item in metadata.outputs] == [
        ("OUTPUT", "BYTES", [1])
    ]

    for method_name in (
        "ModelStreamInfer",
        "ModelConfig",
        "ModelStatistics",
        "RepositoryIndex",
        "RepositoryModelLoad",
        "RepositoryModelUnload",
        "TraceSetting",
        "LogSettings",
    ):
        context = _AbortingRequestContext(True, None)
        with pytest.raises(_RequestAborted):
            getattr(servicer, method_name)(None, context)
        assert context.status == grpc.StatusCode.UNIMPLEMENTED


def test_grpc_server_round_trips_a_real_triton_request():
    server = TritonCompatGrpcServer(
        "grpc-roundtrip-test",
        bind_address="127.0.0.1:0",
        model_name="model",
        model_inputs=[{"name": "INPUT", "datatype": "FP32", "shape": [2]}],
        model_outputs=[{"name": "OUTPUT", "datatype": "FP32", "shape": [2]}],
        shared_memory_principal_resolver=lambda context: "test-client",
    )
    server.state.set_sink_ready(True)

    def resolve_request():
        pending = server.state.dequeue(timeout=1)
        server.state.resolve(
            pending.source_id,
            PreparedInferResponse(
                model_name="model",
                model_version="",
                request_id=pending.request.grpc_request_id,
                outputs=[
                    PreparedOutputTensor(
                        "OUTPUT", np.asarray([3.0, 4.0], dtype=np.float32), "FP32"
                    )
                ],
            ),
        )

    resolver = threading.Thread(target=resolve_request)
    resolver.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
    try:
        grpc.channel_ready_future(channel).result(timeout=1)
        request = service_pb2.ModelInferRequest(model_name="model", id="request-1")
        input_tensor = request.inputs.add()
        input_tensor.name = "INPUT"
        input_tensor.datatype = "FP32"
        input_tensor.shape.extend([2])
        request.raw_input_contents.append(
            np.asarray([1.5, 2.5], dtype=np.float32).tobytes()
        )
        request.outputs.add().name = "OUTPUT"

        response = service_pb2_grpc.GRPCInferenceServiceStub(channel).ModelInfer(
            request, timeout=1
        )
    finally:
        channel.close()
        assert server.stop().wait(2)
    resolver.join(timeout=1)

    assert not resolver.is_alive()
    assert np.allclose(
        np.frombuffer(response.raw_output_contents[0], dtype=np.float32), [3.0, 4.0]
    )


def test_grpc_server_round_trips_a_full_hd_frame():
    # One 1920 x 1080 RGB frame is about 6 MB, more than gRPC's default limit of 4 MiB.
    frame = np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    server = TritonCompatGrpcServer(
        "grpc-full-hd-test",
        bind_address="127.0.0.1:0",
        model_name="model",
        model_inputs=[{"name": "FRAME", "datatype": "UINT8", "shape": list(frame.shape)}],
        model_outputs=[{"name": "ECHO", "datatype": "UINT8", "shape": list(frame.shape)}],
    )
    server.state.set_sink_ready(True)

    def echo_frame():
        pending = server.state.dequeue(timeout=5)
        server.state.resolve(
            pending.source_id,
            PreparedInferResponse(
                model_name="model",
                model_version="",
                request_id=pending.request.grpc_request_id,
                outputs=[PreparedOutputTensor("ECHO", pending.request.inputs["FRAME"], "UINT8")],
            ),
        )

    resolver = threading.Thread(target=echo_frame)
    resolver.start()
    # The client accepts answers of any size, as tritonclient does.
    channel = grpc.insecure_channel(
        f"127.0.0.1:{server.port}", options=[("grpc.max_receive_message_length", -1)]
    )
    try:
        grpc.channel_ready_future(channel).result(timeout=1)
        request = service_pb2.ModelInferRequest(model_name="model")
        input_tensor = request.inputs.add()
        input_tensor.name = "FRAME"
        input_tensor.datatype = "UINT8"
        input_tensor.shape.extend(frame.shape)
        request.raw_input_contents.append(frame.tobytes())
        request.outputs.add().name = "ECHO"

        response = service_pb2_grpc.GRPCInferenceServiceStub(channel).ModelInfer(
            request, timeout=10
        )
    finally:
        channel.close()
        assert server.stop().wait(2)
    resolver.join(timeout=6)

    echoed = np.frombuffer(response.raw_output_contents[0], dtype=np.uint8)
    assert np.array_equal(echoed.reshape(frame.shape), frame)


def test_grpc_server_times_out_and_removes_pending_request():
    server = TritonCompatGrpcServer(
        "grpc-timeout-test",
        bind_address="127.0.0.1:0",
        model_name="model",
        model_inputs=[{"name": "INPUT", "datatype": "FP32", "shape": [2]}],
        request_timeout_seconds=0.01,
    )
    server.state.set_sink_ready(True)
    channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
    try:
        grpc.channel_ready_future(channel).result(timeout=1)
        request = service_pb2.ModelInferRequest(model_name="model")
        input_tensor = request.inputs.add()
        input_tensor.name = "INPUT"
        input_tensor.datatype = "FP32"
        input_tensor.shape.extend([2])
        request.raw_input_contents.append(
            np.asarray([1.5, 2.5], dtype=np.float32).tobytes()
        )

        with pytest.raises(grpc.RpcError) as error:
            service_pb2_grpc.GRPCInferenceServiceStub(channel).ModelInfer(
                request, timeout=1
            )

        assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        assert not server.state._pending
    finally:
        channel.close()
        assert server.stop().wait(2)


def test_grpc_server_round_trips_system_shared_memory():
    server = TritonCompatGrpcServer(
        "grpc-system-shared-memory-test",
        bind_address="127.0.0.1:0",
        model_name="model",
        model_inputs=[{"name": "INPUT", "datatype": "FP32", "shape": [2]}],
        model_outputs=[{"name": "OUTPUT", "datatype": "FP32", "shape": [2]}],
        shared_memory_principal_resolver=lambda context: "test-client",
    )
    input_memory = shared_memory.SharedMemory(create=True, size=8)
    output_memory = shared_memory.SharedMemory(create=True, size=8)
    server.state.set_sink_ready(True)

    def resolve_request():
        pending = server.state.dequeue(timeout=1)
        assert np.allclose(pending.request.inputs["INPUT"], [1.5, 2.5])
        server.state.resolve(
            pending.source_id,
            PreparedInferResponse(
                model_name="model",
                model_version="",
                request_id=pending.request.grpc_request_id,
                outputs=[
                    PreparedOutputTensor(
                        "OUTPUT", np.asarray([3.0, 4.0], dtype=np.float32), "FP32"
                    )
                ],
                requested_outputs={
                    output.name: output for output in pending.request.requested_outputs
                },
            ),
        )

    resolver = threading.Thread(target=resolve_request)
    resolver.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
    try:
        grpc.channel_ready_future(channel).result(timeout=1)
        client = service_pb2_grpc.GRPCInferenceServiceStub(channel)
        input_memory.buf[:] = np.asarray([1.5, 2.5], dtype=np.float32).tobytes()
        client.SystemSharedMemoryRegister(
            service_pb2.SystemSharedMemoryRegisterRequest(
                name="input", key=input_memory.name, offset=0, byte_size=8
            ),
            timeout=1,
        )
        client.SystemSharedMemoryRegister(
            service_pb2.SystemSharedMemoryRegisterRequest(
                name="output", key=output_memory.name, offset=0, byte_size=8
            ),
            timeout=1,
        )
        request = service_pb2.ModelInferRequest(model_name="model", id="request-1")
        input_tensor = request.inputs.add()
        input_tensor.name = "INPUT"
        input_tensor.datatype = "FP32"
        input_tensor.shape.extend([2])
        input_tensor.parameters["shared_memory_region"].string_param = "input"
        input_tensor.parameters["shared_memory_byte_size"].int64_param = 8
        output_tensor = request.outputs.add()
        output_tensor.name = "OUTPUT"
        output_tensor.parameters["shared_memory_region"].string_param = "output"
        output_tensor.parameters["shared_memory_byte_size"].int64_param = 8

        response = client.ModelInfer(request, timeout=1)

        assert list(response.raw_output_contents) == [b""]
        assert np.allclose(
            np.frombuffer(output_memory.buf, dtype=np.float32), [3.0, 4.0]
        )
    finally:
        channel.close()
        assert server.stop().wait(2)
        input_memory.close()
        input_memory.unlink()
        output_memory.close()
        output_memory.unlink()
    resolver.join(timeout=1)

    assert not resolver.is_alive()


def test_load_model_metadata_from_repository(tmp_path):
    model_directory = tmp_path / "detector"
    model_directory.mkdir()
    (model_directory / "config.pbtxt").write_text(
        '''name: "detector-config"
platform: "python"
input [
  { name: "INPUT" data_type: TYPE_FP32 dims: 1 dims: 3 }
]
output [
  { name: "OUTPUT" data_type: TYPE_STRING dims: 1 }
]
''',
        encoding="utf-8",
    )

    assert load_model_metadata_from_repository(str(tmp_path), "detector") == (
        "detector-config",
        "python",
        [{"name": "INPUT", "datatype": "FP32", "shape": [1, 3]}],
        [{"name": "OUTPUT", "datatype": "STRING", "shape": [1]}],
    )
    with pytest.raises(FileNotFoundError, match="not found"):
        load_model_metadata_from_repository(str(tmp_path), "missing")


def test_servicer_shared_memory_rpc_methods_delegate_to_runtime_state():
    servicer = _TritonInferenceServicer(
        "shared-memory-rpc-test", None, "", "python", [], [],
        shared_memory_principal_resolver=lambda context: "test",
    )

    class _State:
        def __init__(self):
            self.calls = []
            self.system_region = type(
                "SystemRegion",
                (), {"name": "system", "key": "/system", "offset": 4, "byte_size": 8},
            )()
            self.cuda_region = type(
                "CudaRegion",
                (), {"name": "cuda", "device_id": 2, "byte_size": 16},
            )()

        def register_region(self, principal, name, key, offset, byte_size):
            self.calls.append(("register_system", principal, name, key, offset, byte_size))

        def unregister_region(self, principal, name):
            self.calls.append(("unregister_system", principal, name))

        def system_shared_memory_status(self, principal, name):
            self.calls.append(("status_system", principal, name))
            return {"system": self.system_region}

        def register_cuda_region(self, principal, name, raw_handle, device_id, byte_size):
            self.calls.append(("register_cuda", principal, name, raw_handle, device_id, byte_size))

        def unregister_cuda_region(self, principal, name):
            self.calls.append(("unregister_cuda", principal, name))

        def cuda_status(self, principal, name):
            self.calls.append(("status_cuda", principal, name))
            return {"cuda": self.cuda_region}

    state = _State()
    servicer.state = state

    servicer.SystemSharedMemoryRegister(
        SimpleNamespace(name="system", key="/system", offset=4, byte_size=8), None
    )
    system_status = servicer.SystemSharedMemoryStatus(SimpleNamespace(name=""), None)
    servicer.SystemSharedMemoryUnregister(SimpleNamespace(name=""), None)
    servicer.CudaSharedMemoryRegister(
        SimpleNamespace(name="cuda", raw_handle=b"handle", device_id=2, byte_size=16),
        None,
    )
    cuda_status = servicer.CudaSharedMemoryStatus(SimpleNamespace(name="cuda"), None)
    servicer.CudaSharedMemoryUnregister(SimpleNamespace(name="cuda"), None)

    assert system_status.regions["system"].key == "/system"
    assert system_status.regions["system"].offset == 4
    assert cuda_status.regions["cuda"].device_id == 2
    assert state.calls == [
        ("register_system", "test", "system", "/system", 4, 8),
        ("status_system", "test", None),
        ("unregister_system", "test", None),
        ("register_cuda", "test", "cuda", b"handle", 2, 16),
        ("status_cuda", "test", "cuda"),
        ("unregister_cuda", "test", "cuda"),
    ]


class _PicklePayload:
    def __reduce__(self):
        return (setattr, (_PicklePayload, "unpickled", True))


class _RequestServiceState:
    def get_pending_context(self, source_id):
        raise AssertionError("Malformed messages must not reach service state")

    def resolve(self, source_id, response):
        raise AssertionError("Malformed messages must not reach service state")


class _IpcRequestServiceState:
    def __init__(self):
        self.context = PendingRequestContext(
            requested_outputs=[RequestedOutput("output")],
            model_name="model",
            model_version="1",
            grpc_request_id="request",
            model_outputs=[{"name": "output", "datatype": "FP32", "shape": [1]}],
        )
        self.response = None
        self.error = None

    def get_pending_context(self, source_id):
        assert source_id == 7
        return self.context

    def resolve(self, source_id, response):
        assert source_id == 7
        self.response = response
        return True

    def reject(self, source_id, error):
        assert source_id == 7
        self.error = error
        return True


def test_request_service_rejects_pickle_payload_without_unpickling():
    _PicklePayload.unpickled = False
    service = TritonRequestService("pickle-test", _RequestServiceState())
    connection = Client(
        service.credentials.address, authkey=service.credentials.authkey
    )
    try:
        connection.send_bytes(pickle.dumps(_PicklePayload()))
        assert b"success" in connection.recv_bytes()
    finally:
        connection.close()

    assert not _PicklePayload.unpickled


def test_request_service_rejects_client_with_wrong_capability():
    service = TritonRequestService("wrong-capability-test", _RequestServiceState())
    try:
        with pytest.raises(AuthenticationError):
            Client(service.credentials.address, authkey=b"not-the-request-service-key")
    finally:
        service.close()


def test_request_service_discovery_exposes_generated_credentials_to_sink():
    request_service = TritonRequestService(
        "credential-discovery-test", _RequestServiceState()
    )
    discovery = TritonRequestServiceDiscovery(
        "credential-discovery-test", request_service.credentials
    )
    try:
        assert (
            get_discovered_request_service_credentials("credential-discovery-test")
            == request_service.credentials
        )
    finally:
        discovery.close()
        request_service.close()


def test_request_service_transfers_context_responses_and_rejections():
    state = _IpcRequestServiceState()
    service = TritonRequestService("request-service-roundtrip", state)
    response = PreparedInferResponse(
        model_name="model",
        model_version="1",
        request_id="request",
        outputs=[
            PreparedOutputTensor("output", np.asarray([1.5], dtype=np.float32), "FP32")
        ],
    )
    try:
        assert get_process_request_context(service.credentials, 7) == state.context
        assert resolve_process_request(service.credentials, 7, response)
        assert np.array_equal(state.response.outputs[0].array, response.outputs[0].array)
        assert reject_process_request(service.credentials, 7, ValueError("failed"))
        assert isinstance(state.error, RuntimeError)
        assert str(state.error) == "failed"
    finally:
        service.close()


def test_normalize_tensor_metadata_validates_and_copies_values():
    metadata = _normalize_tensor_metadata(
        [{"name": "input", "datatype": "FP32", "shape": (1, 2)}], "inputs"
    )

    assert metadata == [{"name": "input", "datatype": "FP32", "shape": [1, 2]}]
    with pytest.raises(ValueError, match="non-empty"):
        _normalize_tensor_metadata([{"name": "", "datatype": "FP32", "shape": []}], "inputs")


@pytest.mark.parametrize("order", [["TOKEN"], ["TOKEN", "TOKEN"], ["TOKEN", ""], "TF"])
def test_normalize_tensor_metadata_requires_a_unique_label_for_each_axis(order):
    with pytest.raises(ValueError, match=r"outputs\[0\].*scores.*tensor_order"):
        _normalize_tensor_metadata(
            [{"name": "scores", "datatype": "FP32", "shape": [-1, 2],
              "tensor_order": order}],
            "outputs",
        )


def test_build_model_infer_response_serializes_inline_outputs():
    response = PreparedInferResponse(
        model_name="model",
        model_version="1",
        request_id="request",
        outputs=[
            PreparedOutputTensor("scores", np.asarray([1.5], dtype=np.float32), "FP32"),
            PreparedOutputTensor("label", np.asarray([b"calf"], dtype=np.object_), "BYTES"),
        ],
    )

    grpc_response = _build_model_infer_response(response, TritonServerState())

    assert grpc_response.model_name == "model"
    assert [output.name for output in grpc_response.outputs] == ["scores", "label"]
    assert list(grpc_response.raw_output_contents) == [
        np.asarray([1.5], dtype=np.float32).tobytes(),
        encode_triton_bytes_tensor(np.asarray([b"calf"], dtype=np.object_)),
    ]


def test_build_model_infer_response_keeps_raw_output_slots_after_shared_memory():
    output_buffer = bytearray(8)
    state = TritonServerState()
    state._regions["test"] = {
        "shared": SystemSharedMemoryRegion(
            "shared", "/shared", 0, 8, type("Handle", (), {"buf": output_buffer})()
        )
    }
    response = PreparedInferResponse(
        model_name="model",
        model_version="",
        request_id="request",
        outputs=[
            PreparedOutputTensor("SHARED", np.asarray([1.0, 2.0], dtype=np.float32), "FP32"),
            PreparedOutputTensor("INLINE", np.asarray([3.0, 4.0], dtype=np.float32), "FP32"),
        ],
        requested_outputs={
            "SHARED": RequestedOutput(
                "SHARED", shared_memory_region="shared", shared_memory_byte_size=8
            ),
            "INLINE": RequestedOutput("INLINE"),
        },
    )

    grpc_response = _build_model_infer_response(response, state, "test")

    assert list(grpc_response.raw_output_contents) == [
        b"", np.asarray([3.0, 4.0], dtype=np.float32).tobytes()
    ]
    assert np.allclose(np.frombuffer(output_buffer, dtype=np.float32), [1.0, 2.0])


class _Contents:
    def __init__(self, fp32_contents=None, bytes_contents=None):
        self.bool_contents = []
        self.int_contents = []
        self.int64_contents = []
        self.uint_contents = []
        self.uint64_contents = []
        self.fp32_contents = fp32_contents or []
        self.fp64_contents = []
        self.bytes_contents = bytes_contents or []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bool_param", False),
        ("int64_param", 0),
        ("uint64_param", 0),
        ("double_param", 0.0),
        ("string_param", ""),
    ],
)
def test_extract_parameter_value_preserves_protobuf_oneof_defaults(field, value):
    parameter = service_pb2.InferParameter(**{field: value})

    assert extract_parameter_value(parameter) == value


def test_extract_parameter_value_returns_none_for_unset_protobuf_oneof():
    assert extract_parameter_value(service_pb2.InferParameter()) is None


class _Input:
    def __init__(self, name, datatype, shape, contents=None, parameters=None):
        self.name = name
        self.datatype = datatype
        self.shape = shape
        self.contents = contents or _Contents()
        self.parameters = parameters or {}


def test_roundtrip_bytes_tensor():
    original = np.asarray([b"a", b"bb"], dtype=np.object_)
    encoded = encode_triton_bytes_tensor(original)
    decoded = decode_triton_bytes_tensor(encoded, expected_items=2)
    assert decoded.tolist() == original.tolist()


def test_build_empty_outputs_has_no_transport_configuration():
    outputs = build_empty_outputs(
        [
            RequestedOutput(
                "SCORES",
                shared_memory_region="output-region",
                shared_memory_offset=8,
                shared_memory_byte_size=16,
            ),
            RequestedOutput("metadata"),
        ],
        [
            {"name": "SCORES", "datatype": "FP32", "shape": [-1, 4]},
            {"name": "metadata", "datatype": "BYTES", "shape": [1]},
        ],
        metadata_output_name="metadata",
    )

    scores, metadata = outputs
    assert scores.array.shape == (0, 4)
    assert scores.array.dtype == np.float32
    assert scores.shared_memory_region == "output-region"
    assert scores.shared_memory_offset == 8
    assert scores.shared_memory_byte_size == 16
    assert metadata.array.tolist() == [b'{"detections":[]}']


def test_tensor_to_numpy_from_raw_bytes():
    input_tensor = _Input("INPUT", "FP32", [2], parameters={})
    raw_input_contents = [np.asarray([1.5, 2.5], dtype=np.float32).tobytes()]

    result = tensor_to_numpy(input_tensor, raw_input_contents, 0, {})

    assert np.allclose(result, np.asarray([1.5, 2.5], dtype=np.float32))


def test_tensor_to_numpy_from_typed_contents():
    input_tensor = _Input(
        "INPUT",
        "FP32",
        [2],
        contents=_Contents(fp32_contents=[3.0, 4.0]),
        parameters={},
    )

    result = tensor_to_numpy(input_tensor, [], 0, {})

    assert np.allclose(result, np.asarray([3.0, 4.0], dtype=np.float32))


def test_register_cuda_region_and_status(monkeypatch):
    opened = []
    closed = []

    def fake_open(raw_handle, device_id):
        opened.append((raw_handle, device_id))
        return "cuda-handle", 0x1234

    def fake_close(base_addr, device_id):
        closed.append((base_addr, device_id))

    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.open_cuda_shared_memory_region",
        fake_open,
    )
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.close_cuda_shared_memory_region",
        fake_close,
    )
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.cuda_allocation_size", lambda *args: 128
    )

    state = TritonServerState()
    state.register_cuda_region("test", "cuda-input", b"ZmFrZS1oYW5kbGU=", 1, 128)

    regions = state.cuda_status("test")
    assert list(regions) == ["cuda-input"]
    assert regions["cuda-input"].device_id == 1
    assert regions["cuda-input"].byte_size == 128
    assert opened == [(b"ZmFrZS1oYW5kbGU=", 1)]

    state.unregister_cuda_region("test", "cuda-input")
    assert closed == [(0x1234, 1)]
    assert state.cuda_status("test") == {}


def test_register_cuda_region_rejects_negative_byte_size(monkeypatch):
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.open_cuda_shared_memory_region",
        lambda raw_handle, device_id: pytest.fail("CUDA mapping should not open"),
    )

    with pytest.raises(ValueError, match="byte size"):
        TritonServerState().register_cuda_region("test", "cuda-input", b"handle", 0, -1)


def test_register_cuda_region_rejects_size_larger_than_allocation(monkeypatch):
    closed = []
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.open_cuda_shared_memory_region",
        lambda raw_handle, device_id: ("handle", 0x1234),
    )
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.cuda_allocation_size", lambda *args: 8
    )
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.close_cuda_shared_memory_region",
        lambda base_addr, device_id: closed.append((base_addr, device_id)),
    )

    with pytest.raises(ValueError, match="exceeds the allocation"):
        TritonServerState().register_cuda_region("test", "input", b"handle", 0, 16)

    assert closed == [(0x1234, 0)]


def test_retired_cuda_region_closes_after_final_capsule_lease(monkeypatch):
    closed = []
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.close_cuda_shared_memory_region",
        lambda base_addr, device_id: closed.append((base_addr, device_id)),
    )
    region = CudaSharedMemoryRegion("input", b"handle", 0, 8, "handle", 0x1234)

    region.acquire_capsule_lease()
    region.close()
    assert closed == []

    region.release_capsule_lease()
    assert closed == [(0x1234, 0)]


@pytest.mark.parametrize("consumed", [True, False], ids=["consumed", "not-consumed"])
def test_retired_cuda_region_closes_when_dlpack_capsule_is_freed(monkeypatch, consumed):
    # Host memory (device_id -1) lets numpy act as the DLPack consumer.
    # The lease logic is the same for CUDA memory.
    closed = []
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.close_cuda_shared_memory_region",
        lambda base_addr, device_id: closed.append((base_addr, device_id)),
    )
    host_buffer = (ctypes.c_float * 4)(1, 2, 3, 4)
    address = ctypes.addressof(host_buffer)
    region = CudaSharedMemoryRegion("input", b"handle", -1, 16, None, address)
    tensor = SharedMemoryTensor("FP32", [4], address, 0, 16, -1, region)

    if consumed:
        array = np.from_dlpack(tensor)
        assert array.tolist() == [1.0, 2.0, 3.0, 4.0]
        del array
    else:
        tensor.__dlpack__()  # the capsule is dropped at once
    del tensor
    gc.collect()
    region.close()

    # gc.collect() can also free leftovers of other tests, so look only at this region.
    assert closed.count((address, -1)) == 1


def test_register_region_rejects_ranges_outside_the_backing_object(monkeypatch):
    handles = []

    class _Handle:
        def __init__(self):
            self.buf = bytearray(16)
            self.closed = False

        def close(self):
            self.closed = True

    def open_region(name, offset, byte_size):
        handle = _Handle()
        handles.append(handle)
        return handle

    monkeypatch.setattr(
        TritonServerState,
        "_open_system_shared_memory_region",
        staticmethod(open_region),
    )

    state = TritonServerState()
    for offset, byte_size in ((-1, 1), (0, -1), (8, 9)):
        with pytest.raises(ValueError):
            state.register_region("test", "input", "/input", offset, byte_size)

    assert all(handle.closed for handle in handles)
    assert state.system_regions("test") == {}


def test_system_shared_memory_regions_are_isolated_by_principal(monkeypatch):
    handles = []

    class _Handle:
        def __init__(self):
            self.buf = bytearray(8)
            self.closed = False

        def close(self):
            self.closed = True

    def open_region(name, offset, byte_size):
        handle = _Handle()
        handles.append(handle)
        return handle

    monkeypatch.setattr(
        TritonServerState,
        "_open_system_shared_memory_region",
        staticmethod(open_region),
    )

    state = TritonServerState()
    state.register_region("client-a", "shared", "/a", 0, 8)
    state.register_region("client-b", "shared", "/b", 0, 8)

    assert state.system_shared_memory_status("client-a")["shared"].key == "/a"
    assert state.system_shared_memory_status("client-b")["shared"].key == "/b"

    state.unregister_region("client-b", "shared")

    assert "shared" in state.system_shared_memory_status("client-a")
    assert state.system_shared_memory_status("client-b") == {}
    assert not handles[0].closed
    assert handles[1].closed


def test_system_shared_memory_region_reads_writes_and_checks_bounds():
    class _Handle:
        def __init__(self):
            self.buf = bytearray(12)
            self.closed = False

        def close(self):
            self.closed = True

    handle = _Handle()
    region = SystemSharedMemoryRegion("region", "/region", 4, 4, handle)

    region.write(1, b"ab")

    assert bytes(region.read(1, 2)) == b"ab"
    with pytest.raises(ValueError, match="outside registered region"):
        region.read(3, 2)
    with pytest.raises(ValueError, match="outside registered region"):
        region.write(4, b"x")

    region.close()
    assert handle.closed


def test_normalize_cuda_ipc_handle_accepts_raw_grpc_bytes():
    raw_handle = b"x" * 64

    result = _normalize_cuda_ipc_handle(raw_handle, 64)

    assert result == raw_handle


def test_normalize_cuda_ipc_handle_decodes_base64_bytes():
    result = _normalize_cuda_ipc_handle(b"eHh4eA==", 4)

    assert result == b"xxxx"


def test_tensor_to_numpy_from_cuda_shared_memory(monkeypatch):
    payload = np.asarray([1.25, 2.5], dtype=np.float32).tobytes()

    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.read_cuda_shared_memory_region",
        lambda base_addr, device_id, offset, size: payload[offset : offset + size],
    )

    input_tensor = _Input(
        "INPUT",
        "FP32",
        [2],
        parameters={
            "shared_memory_region": "cuda-input",
            "shared_memory_byte_size": len(payload),
        },
    )
    regions = {
        "cuda-input": CudaSharedMemoryRegion(
            name="cuda-input",
            raw_handle=b"ZmFrZS1oYW5kbGU=",
            device_id=0,
            byte_size=len(payload),
            cuda_handle="cuda-handle",
            base_addr=0x1234,
        )
    }

    result = tensor_to_numpy(input_tensor, [], 0, regions)

    assert np.allclose(result, np.asarray([1.25, 2.5], dtype=np.float32))


def test_tensor_from_input_returns_dlpack_tensor_for_cuda_shared_memory():
    input_tensor = _Input(
        "INPUT",
        "FP32",
        [2, 3],
        parameters={
            "shared_memory_region": "cuda-input",
            "shared_memory_offset": 16,
            "shared_memory_byte_size": 24,
        },
    )
    regions = {
        "cuda-input": CudaSharedMemoryRegion(
            name="cuda-input",
            raw_handle=b"ZmFrZS1oYW5kbGU=",
            device_id=3,
            byte_size=128,
            cuda_handle="cuda-handle",
            base_addr=0x1234,
        )
    }

    result = tensor_from_input(input_tensor, [], 0, regions)

    assert isinstance(result, SharedMemoryTensor)
    dl_device_type, device_id = result.__dlpack_device__()
    assert int(dl_device_type) == 2
    assert device_id == 3


def test_tensor_from_input_rejects_cuda_tensor_larger_than_requested_allocation():
    input_tensor = _Input(
        "INPUT",
        "FP32",
        [2, 3],
        parameters={
            "shared_memory_region": "cuda-input",
            "shared_memory_offset": 16,
            "shared_memory_byte_size": 20,
        },
    )
    regions = {
        "cuda-input": CudaSharedMemoryRegion(
            name="cuda-input",
            raw_handle=b"ZmFrZS1oYW5kbGU=",
            device_id=3,
            byte_size=128,
            cuda_handle="cuda-handle",
            base_addr=0x1234,
        )
    }

    with pytest.raises(ValueError, match="does not match the requested allocation"):
        tensor_from_input(input_tensor, [], 0, regions)


def test_tensor_from_input_rejects_cuda_tensor_outside_registered_region():
    input_tensor = _Input(
        "INPUT",
        "FP32",
        [2],
        parameters={
            "shared_memory_region": "cuda-input",
            "shared_memory_offset": 4,
            "shared_memory_byte_size": 8,
        },
    )
    regions = {
        "cuda-input": CudaSharedMemoryRegion(
            name="cuda-input",
            raw_handle=b"ZmFrZS1oYW5kbGU=",
            device_id=3,
            byte_size=8,
            cuda_handle="cuda-handle",
            base_addr=0x1234,
        )
    }

    with pytest.raises(ValueError, match="outside registered region"):
        tensor_from_input(input_tensor, [], 0, regions)


def test_tensor_from_input_rejects_cuda_tensor_with_overflowing_shape():
    input_tensor = _Input(
        "INPUT",
        "FP32",
        [2**62, 4],
        parameters={
            "shared_memory_region": "cuda-input",
            "shared_memory_byte_size": 16,
        },
    )
    regions = {
        "cuda-input": CudaSharedMemoryRegion(
            name="cuda-input",
            raw_handle=b"ZmFrZS1oYW5kbGU=",
            device_id=3,
            byte_size=16,
            cuda_handle="cuda-handle",
            base_addr=0x1234,
        )
    }

    with pytest.raises(ValueError, match="does not match the requested allocation"):
        tensor_from_input(input_tensor, [], 0, regions)


def test_build_model_infer_response_writes_cuda_shared_memory(monkeypatch):
    writes = []

    def fake_write(base_addr, device_id, offset, payload):
        writes.append((base_addr, device_id, offset, payload))

    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.write_cuda_shared_memory_region",
        fake_write,
    )

    state = TritonServerState()
    state._cuda_regions["test"] = {"cuda-output": CudaSharedMemoryRegion(
        name="cuda-output",
        raw_handle=b"ZmFrZS1oYW5kbGU=",
        device_id=2,
        byte_size=64,
        cuda_handle="cuda-handle",
        base_addr=0x4321,
    )}
    response = PreparedInferResponse(
        model_name="model",
        model_version="1",
        request_id="req-1",
        outputs=[
            PreparedOutputTensor(
                name="OUTPUT",
                array=np.asarray([9.0, 10.0], dtype=np.float32),
                datatype="FP32",
            )
        ],
        requested_outputs={
            "OUTPUT": RequestedOutput(
                "OUTPUT",
                shared_memory_region="cuda-output",
                shared_memory_offset=8,
                shared_memory_byte_size=16,
            )
        },
    )

    grpc_response = _build_model_infer_response(response, state, "test")

    assert list(grpc_response.raw_output_contents) == [b""]
    assert writes == [
        (
            0x4321,
            2,
            8,
            np.asarray([9.0, 10.0], dtype=np.float32).tobytes(),
        )
    ]


def test_register_region_does_not_hand_the_segment_to_the_resource_tracker(monkeypatch):
    # The resource tracker unlinks every segment registered with it when the process
    # ends. The segment belongs to the client, so the server must not register it.
    client_memory = shared_memory.SharedMemory(create=True, size=8)
    tracked = []
    monkeypatch.setattr(
        "multiprocessing.resource_tracker.register",
        lambda name, resource_type: tracked.append(name),
    )

    state = TritonServerState()
    try:
        state.register_region("test", "input", client_memory.name, 0, 8)
        state.close()
        assert tracked == []
    finally:
        client_memory.close()
        client_memory.unlink()


@pytest.mark.parametrize("key", ["", "/", "..", "a/b", "/../../etc/passwd", "x\0y"])
def test_register_region_rejects_keys_that_are_not_shared_memory_names(key):
    state = TritonServerState()

    with pytest.raises(ValueError, match="shared memory key"):
        state.register_region("test", "input", key, 0, 8)

    assert state.system_regions("test") == {}


def test_register_region_maps_the_object_in_dev_shm(monkeypatch):
    opened = []
    mmaps = []
    closed_fds = []

    class _FakeBuffer:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.os.open",
        lambda path, flags: opened.append((path, flags)) or 17,
    )
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.mmap.mmap",
        lambda fd, size, access: mmaps.append((fd, size, access)) or _FakeBuffer(),
    )
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.os.close",
        lambda fd: closed_fds.append(fd),
    )
    monkeypatch.setattr(
        "deepbriq_triton_compat_server.runtime.os.fstat",
        lambda fd: type("Stat", (), {"st_size": 72})(),
    )

    state = TritonServerState()
    state.register_region("test", "input", "/triton_shm_demo", 8, 64)

    regions = state.system_shared_memory_status("test")
    assert list(regions) == ["input"]
    assert opened == [("/dev/shm/triton_shm_demo", 2)]
    assert mmaps == [(17, 72, 2)]

    state.unregister_region("test", "input")
    assert closed_fds == [17]
