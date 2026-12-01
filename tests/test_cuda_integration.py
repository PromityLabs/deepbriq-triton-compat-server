"""GPU-only integration tests for CUDA IPC shared-memory regions."""

import ctypes
import gc
import multiprocessing
from dataclasses import dataclass

import pytest
from tritonclient.utils import _dlpack

from deepbriq_triton_compat_server.runtime import TritonServerState, tensor_from_input

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    pytest.skip("CUDA bindings are not installed", allow_module_level=True)


_INITIAL_PAYLOAD = b"cuda-ipc-input!"
_UPDATED_PAYLOAD = b"cuda-ipc-output"


def _check_cuda(result, operation):
    status = result[0]
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{operation} failed: {status}")
    return result[1:]


def _cuda_ipc_owner(connection, device_id, payload):
    """Own a CUDA allocation until the importing process finishes with it."""
    device_pointer = None
    close_requested = False
    try:
        _check_cuda(cudart.cudaSetDevice(device_id), "cudaSetDevice")
        (device_pointer,) = _check_cuda(cudart.cudaMalloc(len(payload)), "cudaMalloc")
        host_buffer = ctypes.create_string_buffer(payload, len(payload))
        _check_cuda(
            cudart.cudaMemcpy(
                device_pointer,
                host_buffer,
                len(payload),
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            ),
            "cudaMemcpy host to device",
        )
        # The copy from pageable memory may still run on the device; the payload
        # must be there before the handle is handed to the importer.
        _check_cuda(cudart.cudaStreamSynchronize(0), "cudaStreamSynchronize")
        (handle,) = _check_cuda(
            cudart.cudaIpcGetMemHandle(device_pointer), "cudaIpcGetMemHandle"
        )
        connection.send(("ready", ctypes.string_at(handle.getPtr(), 64)))
        while True:
            operation = connection.recv()
            if operation == "read":
                output = (ctypes.c_byte * len(payload))()
                _check_cuda(
                    cudart.cudaMemcpy(
                        output,
                        device_pointer,
                        len(payload),
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    ),
                    "cudaMemcpy device to host",
                )
                connection.send(("payload", bytes(output)))
            elif operation == "close":
                close_requested = True
                break
            else:
                raise ValueError(f"Unknown CUDA IPC owner operation: {operation}")
    except BaseException as error:
        connection.send(("error", repr(error)))
    finally:
        if device_pointer is not None:
            _check_cuda(cudart.cudaFree(device_pointer), "cudaFree")
        if close_requested:
            connection.send(("closed", None))
        connection.close()


@dataclass
class _CudaIpcAllocation:
    connection: object
    process: multiprocessing.Process
    handle: bytes
    device_id: int
    initial_payload: bytes

    def read_payload(self):
        self.connection.send("read")
        assert self.connection.poll(10), "CUDA IPC owner did not return a payload"
        kind, payload = self.connection.recv()
        assert kind == "payload", payload
        return payload


@pytest.fixture
def cuda_ipc_allocation():
    status, device_count = cudart.cudaGetDeviceCount()
    if status != cudart.cudaError_t.cudaSuccess or device_count < 1:
        pytest.skip("No usable CUDA device is available")

    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe()
    process = context.Process(
        target=_cuda_ipc_owner,
        args=(child_connection, 0, _INITIAL_PAYLOAD),
    )
    process.start()
    child_connection.close()
    try:
        assert parent_connection.poll(10), "CUDA IPC owner did not start"
        kind, payload = parent_connection.recv()
        assert kind == "ready", payload
        yield _CudaIpcAllocation(
            parent_connection, process, payload, 0, _INITIAL_PAYLOAD
        )
    finally:
        shutdown_error = None
        if process.is_alive():
            try:
                parent_connection.send("close")
                if not parent_connection.poll(10):
                    shutdown_error = "CUDA IPC owner did not stop"
                elif parent_connection.recv()[0] != "closed":
                    shutdown_error = "CUDA IPC owner did not close cleanly"
            except (BrokenPipeError, EOFError):
                shutdown_error = "CUDA IPC owner closed its pipe unexpectedly"
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join()
        parent_connection.close()
        assert shutdown_error is None, shutdown_error
        assert process.exitcode == 0


def test_cuda_ipc_region_round_trips_real_device_memory(
    cuda_ipc_allocation, monkeypatch
):
    """Register an exported CUDA allocation and transfer bytes through it."""
    state = TritonServerState()
    state.register_cuda_region(
        "test",
        "cuda-input",
        cuda_ipc_allocation.handle,
        cuda_ipc_allocation.device_id,
        len(cuda_ipc_allocation.initial_payload),
    )
    region = state.cuda_regions("test")["cuda-input"]
    closed_mappings = []
    from deepbriq_triton_compat_server import runtime

    close_mapping = runtime.close_cuda_shared_memory_region

    def record_close(base_addr, device_id):
        close_mapping(base_addr, device_id)
        closed_mappings.append((base_addr, device_id))

    monkeypatch.setattr(runtime, "close_cuda_shared_memory_region", record_close)
    try:
        assert region.read(0, len(cuda_ipc_allocation.initial_payload)) == (
            cuda_ipc_allocation.initial_payload
        )

        region.write(0, _UPDATED_PAYLOAD)
        assert cuda_ipc_allocation.read_payload() == _UPDATED_PAYLOAD
    finally:
        state.unregister_cuda_region("test", "cuda-input")
    assert closed_mappings == [(region.base_addr, cuda_ipc_allocation.device_id)]


def test_cuda_ipc_region_exports_cuda_dlpack_tensor(cuda_ipc_allocation):
    """Expose a real imported allocation through the DLPack producer contract."""
    state = TritonServerState()
    state.register_cuda_region(
        "test",
        "cuda-input",
        cuda_ipc_allocation.handle,
        cuda_ipc_allocation.device_id,
        len(cuda_ipc_allocation.initial_payload),
    )
    try:
        input_tensor = type(
            "Input",
            (),
            {
                "datatype": "UINT8",
                "shape": [len(cuda_ipc_allocation.initial_payload)],
                "parameters": {
                    "shared_memory_region": "cuda-input",
                    "shared_memory_byte_size": len(cuda_ipc_allocation.initial_payload),
                },
            },
        )()
        tensor = tensor_from_input(
            input_tensor, [], 0, state.cuda_regions("test")
        )

        device_type, device_id = tensor.__dlpack_device__()
        assert int(device_type) == 2
        assert device_id == cuda_ipc_allocation.device_id
        capsule = tensor.__dlpack__()
        capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        capsule_pointer.restype = ctypes.c_void_p
        managed_tensor = _dlpack.DLManagedTensor.from_address(
            capsule_pointer(capsule, b"dltensor")
        )
        output = (ctypes.c_byte * len(cuda_ipc_allocation.initial_payload))()
        _check_cuda(
            cudart.cudaMemcpy(
                output,
                managed_tensor.dl_tensor.data + managed_tensor.dl_tensor.byte_offset,
                len(output),
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            ),
            "cudaMemcpy DLPack tensor to host",
        )
        assert bytes(output) == cuda_ipc_allocation.initial_payload
        del capsule
        gc.collect()
    finally:
        state.unregister_cuda_region("test", "cuda-input")


def test_cuda_ipc_region_rejects_out_of_range_transfers(cuda_ipc_allocation):
    """Reject transfers that would extend beyond a real registered allocation."""
    state = TritonServerState()
    state.register_cuda_region(
        "test",
        "cuda-input",
        cuda_ipc_allocation.handle,
        cuda_ipc_allocation.device_id,
        len(cuda_ipc_allocation.initial_payload),
    )
    try:
        region = state.cuda_regions("test")["cuda-input"]
        with pytest.raises(ValueError, match="outside registered region"):
            region.read(len(cuda_ipc_allocation.initial_payload), 1)
        with pytest.raises(ValueError, match="outside registered region"):
            region.write(len(cuda_ipc_allocation.initial_payload), b"x")
    finally:
        state.unregister_cuda_region("test", "cuda-input")
