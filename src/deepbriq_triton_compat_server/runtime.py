"""Runtime state, tensor conversion, and shared-memory support for Triton RPCs.

``TritonServerState`` is the bridge between the protocol-facing gRPC source and
application-specific sinks. The source enqueues a ``ParsedInferRequest`` and
waits on its ``PendingRequest.done`` event. A sink dequeues it, produces a
``PreparedInferResponse``, and calls ``resolve`` (or ``reject`` on failure).
The source then serializes the prepared output in ``grpc_server.py``.

Tensor input data has a strict transport priority: a referenced shared-memory
region wins over ``raw_input_contents``, which wins over protobuf ``contents``.
System-memory inputs become NumPy arrays. Numeric CUDA inputs are exposed as
DLPack providers instead, so compatible consumers can avoid a host-memory copy.
"""

from __future__ import annotations

import collections
import ctypes
import logging
import math
import mmap
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from tritonclient.utils import _dlpack

from .request_service import (
    RequestServiceCredentials,
    TritonRequestService,
    TritonRequestServiceDiscovery,
)

logger = logging.getLogger(__name__)


TRITON_TO_NUMPY: Dict[str, np.dtype] = {
    "BOOL": np.dtype(np.bool_),
    "UINT8": np.dtype(np.uint8),
    "UINT16": np.dtype(np.uint16),
    "UINT32": np.dtype(np.uint32),
    "UINT64": np.dtype(np.uint64),
    "INT8": np.dtype(np.int8),
    "INT16": np.dtype(np.int16),
    "INT32": np.dtype(np.int32),
    "INT64": np.dtype(np.int64),
    "FP16": np.dtype(np.float16),
    "FP32": np.dtype(np.float32),
    "FP64": np.dtype(np.float64),
    "BYTES": np.dtype(np.object_),
}

NUMPY_TO_TRITON: Dict[str, str] = {
    np.dtype(np.bool_).str: "BOOL",
    np.dtype(np.uint8).str: "UINT8",
    np.dtype(np.uint16).str: "UINT16",
    np.dtype(np.uint32).str: "UINT32",
    np.dtype(np.uint64).str: "UINT64",
    np.dtype(np.int8).str: "INT8",
    np.dtype(np.int16).str: "INT16",
    np.dtype(np.int32).str: "INT32",
    np.dtype(np.int64).str: "INT64",
    np.dtype(np.float16).str: "FP16",
    np.dtype(np.float32).str: "FP32",
    np.dtype(np.float64).str: "FP64",
    np.dtype(np.object_).str: "BYTES",
}


def triton_dtype_to_numpy(datatype: str) -> np.dtype:
    """Convert a Triton datatype name to a NumPy dtype.

    Args:
        datatype: Triton datatype name, such as `FP32` or `BYTES`.

    Returns:
        Matching NumPy dtype.

    Raises:
        ValueError: If `datatype` is not supported.
    """
    try:
        return TRITON_TO_NUMPY[datatype]
    except KeyError as exc:
        raise ValueError(f"Unsupported Triton datatype: {datatype}") from exc


def numpy_dtype_to_triton(dtype: np.dtype) -> str:
    """Convert a NumPy dtype to a Triton datatype name.

    Args:
        dtype: NumPy-compatible dtype to convert.

    Returns:
        Matching Triton datatype name.

    Raises:
        ValueError: If `dtype` is not supported.
    """
    normalized = np.dtype(dtype)
    try:
        return NUMPY_TO_TRITON[normalized.str]
    except KeyError as exc:
        raise ValueError(f"Unsupported numpy dtype: {normalized}") from exc


def decode_triton_bytes_tensor(buffer: bytes, expected_items: int) -> np.ndarray:
    """Decode Triton's length-prefixed `BYTES` tensor representation.

    Args:
        buffer: Serialized tensor payload.
        expected_items: Number of tensor elements encoded in `buffer`.

    Returns:
        One-dimensional object array containing decoded byte values.

    Raises:
        ValueError: If the payload is truncated, malformed, or has a different
            number of elements than expected.
    """
    values: List[bytes] = []
    cursor = 0
    total = len(buffer)
    while cursor < total:
        if cursor + 4 > total:
            raise ValueError("Malformed Triton BYTES payload")
        # Each element starts with its unsigned little-endian byte length.
        item_size = struct.unpack_from("<I", buffer, cursor)[0]
        cursor += 4
        end = cursor + item_size
        if end > total:
            raise ValueError("Malformed Triton BYTES payload")
        values.append(buffer[cursor:end])
        cursor = end
    if len(values) != expected_items:
        raise ValueError(
            f"Expected {expected_items} BYTES tensor elements, got {len(values)}"
        )
    return np.asarray(values, dtype=np.object_)


def encode_triton_bytes_tensor(array: np.ndarray) -> bytes:
    """Encode an array using Triton's length-prefixed `BYTES` representation.

    Args:
        array: Array-like values to serialize as bytes.

    Returns:
        Serialized payload in Triton's raw tensor format.
    """
    flat = np.asarray(array, dtype=np.object_).reshape(-1)
    encoded = bytearray()
    for item in flat:
        if isinstance(item, str):
            item = item.encode("utf-8")
        elif isinstance(item, np.bytes_):
            item = bytes(item)
        elif not isinstance(item, (bytes, bytearray)):
            item = str(item).encode("utf-8")
        encoded.extend(struct.pack("<I", len(item)))
        encoded.extend(item)
    return bytes(encoded)


def extract_parameter_value(parameter: Any) -> Any:
    """Extract a scalar value from a protobuf parameter.

    Args:
        parameter: Generated protobuf parameter or already-decoded value.

    Returns:
        The populated scalar value, the supplied plain value, or `None` when no
        protobuf scalar field is populated.
    """
    fields = (
        "bool_param",
        "int64_param",
        "string_param",
        "double_param",
        "uint64_param",
    )
    if not any(hasattr(parameter, field) for field in fields):
        return parameter

    which_oneof = getattr(parameter, "WhichOneof", None)
    if callable(which_oneof):
        selected = which_oneof("parameter_choice")
        if selected is None:
            return None
        if selected in fields:
            return getattr(parameter, selected)
        return None

    for field_name in fields:
        if hasattr(parameter, field_name):
            value = getattr(parameter, field_name)
            if field_name == "string_param":
                if value != "":
                    return value
            elif field_name == "bool_param":
                if value is True:
                    return value
            elif value != 0:
                return value
    return None


def get_parameter(parameters: Any, name: str, default: Any = None) -> Any:
    """Retrieve a named parameter from protobuf or dictionary data.

    Args:
        parameters: Parameter mapping or protobuf map to inspect.
        name: Parameter name to retrieve.
        default: Value returned when `name` is absent or unpopulated.

    Returns:
        Decoded parameter value or `default`.
    """
    if parameters is None:
        return default
    if isinstance(parameters, dict):
        if name not in parameters:
            return default
        value = extract_parameter_value(parameters[name])
        return default if value is None else value
    if hasattr(parameters, "__contains__") and name in parameters:
        value = extract_parameter_value(parameters[name])
        return default if value is None else value
    return default


def _tensor_contents_to_numpy(
    contents: Any, datatype: str, shape: Sequence[int]
) -> np.ndarray:
    """Convert protobuf ``InferTensorContents`` to an array of the requested shape."""
    field_names = (
        "bool_contents",
        "int_contents",
        "int64_contents",
        "uint_contents",
        "uint64_contents",
        "fp32_contents",
        "fp64_contents",
        "bytes_contents",
    )
    for field_name in field_names:
        if not hasattr(contents, field_name):
            continue
        values = getattr(contents, field_name)
        if len(values) == 0:
            continue
        if field_name == "bytes_contents":
            array = np.asarray(list(values), dtype=np.object_)
        else:
            array = np.asarray(values, dtype=triton_dtype_to_numpy(datatype))
        return array.reshape(tuple(shape))
    raise ValueError("Tensor contents are empty")


def _request_shape(infer_input: Any) -> tuple[int, ...]:
    """Return the shape of a request input, which must name every dimension.

    A model may declare ``-1`` ("any size"), but a request describes data that
    exists, so each of its dimensions is a size.

    Args:
        infer_input: Generated input-tensor protobuf message.

    Returns:
        The dimensions as integers.

    Raises:
        ValueError: If a dimension is negative.
    """
    shape = tuple(int(dimension) for dimension in infer_input.shape)
    if any(dimension < 0 for dimension in shape):
        raise ValueError(
            f"Input {infer_input.name} has a negative dimension in its shape {list(shape)}"
        )
    return shape


def _check_byte_size(infer_input: Any, byte_size: int, expected_bytes: int) -> None:
    """Refuse input data whose size differs from what its shape and datatype give.

    Args:
        infer_input: Generated input-tensor protobuf message.
        byte_size: Size of the data that the request supplies.
        expected_bytes: Size given by the shape and the datatype.

    Raises:
        ValueError: If the two sizes differ.
    """
    if byte_size != expected_bytes:
        raise ValueError(
            f"Unexpected byte size {byte_size} for input {infer_input.name}, "
            f"expected {expected_bytes}"
        )


def tensor_to_numpy(
    infer_input: Any,
    raw_input_contents: Sequence[bytes],
    raw_index: int,
    regions: Dict[str, "MemoryRegion"],
) -> np.ndarray:
    """Decode one inference input into a NumPy array.

    Shared memory takes precedence over raw input bytes, which take precedence
    over typed protobuf contents.

    Args:
        infer_input: Generated input-tensor protobuf message.
        raw_input_contents: Raw tensor payloads, one for each request input
            that is not read from shared memory.
        raw_index: Index of the entry of `infer_input` in `raw_input_contents`.
        regions: Registered system and CUDA shared-memory regions.

    Returns:
        Decoded NumPy array with the input datatype and shape.

    Raises:
        KeyError: If the selected shared-memory region is not registered.
        ValueError: If tensor data is missing, malformed, or incompatible with
            the requested datatype and shape, including numeric data of
            another size than the shape gives.
    """
    region_name = get_parameter(infer_input.parameters, "shared_memory_region")
    region_offset = int(
        get_parameter(infer_input.parameters, "shared_memory_offset", 0)
    )
    region_size = get_parameter(infer_input.parameters, "shared_memory_byte_size")
    dtype = triton_dtype_to_numpy(infer_input.datatype)
    shape = _request_shape(infer_input)
    expected_items = int(np.prod(shape, dtype=np.int64))
    expected_bytes = expected_items * dtype.itemsize

    if region_name is not None:
        # A registered region is authoritative over any inline protobuf payload.
        if region_name not in regions:
            raise KeyError(f"Shared memory region not registered: {region_name}")
        if region_size is None:
            raise ValueError("shared_memory_byte_size must be provided")
        region = regions[region_name]
        if infer_input.datatype != "BYTES":
            _check_byte_size(infer_input, int(region_size), expected_bytes)
        buffer = region.read(region_offset, int(region_size))
        if infer_input.datatype == "BYTES":
            return decode_triton_bytes_tensor(bytes(buffer), expected_items).reshape(
                shape
            )
        return (
            np.frombuffer(buffer, dtype=dtype, count=expected_items)
            .reshape(shape)
            .copy()
        )

    if raw_index < len(raw_input_contents):
        payload = raw_input_contents[raw_index]
        if infer_input.datatype == "BYTES":
            return decode_triton_bytes_tensor(payload, expected_items).reshape(shape)
        _check_byte_size(infer_input, len(payload), expected_bytes)
        return (
            np.frombuffer(payload, dtype=dtype, count=expected_items)
            .reshape(shape)
            .copy()
        )

    return _tensor_contents_to_numpy(infer_input.contents, infer_input.datatype, shape)


def tensor_from_input(
    infer_input: Any,
    raw_input_contents: Sequence[bytes],
    raw_index: int,
    regions: Dict[str, "MemoryRegion"],
) -> Any:
    """Decode one input as NumPy data or a zero-copy CUDA DLPack provider.

    Args:
        infer_input: Generated input-tensor protobuf message.
        raw_input_contents: Raw tensor payloads, one for each request input
            that is not read from shared memory.
        raw_index: Index of the entry of `infer_input` in `raw_input_contents`.
        regions: Registered system and CUDA shared-memory regions.

    Returns:
        NumPy array for standard transports, or `SharedMemoryTensor` for a
        numeric CUDA shared-memory input.

    Raises:
        KeyError: If the selected shared-memory region is not registered.
        ValueError: If the tensor declaration or backing memory is invalid.
    """
    region_name = get_parameter(infer_input.parameters, "shared_memory_region")
    if region_name is None:
        return tensor_to_numpy(infer_input, raw_input_contents, raw_index, regions)

    region = regions.get(region_name)
    if isinstance(region, CudaSharedMemoryRegion) and infer_input.datatype != "BYTES":
        # DLPack lets CUDA-aware consumers read numeric tensors without a host copy.
        region_offset = int(
            get_parameter(infer_input.parameters, "shared_memory_offset", 0)
        )
        return region.as_tensor(
            infer_input.datatype,
            _request_shape(infer_input),
            region_offset,
            get_parameter(infer_input.parameters, "shared_memory_byte_size"),
        )

    return tensor_to_numpy(infer_input, raw_input_contents, raw_index, regions)


class SharedMemoryTensor:
    """Expose a non-owning shared-memory range through the DLPack protocol.

    The owner of the registered memory region must outlive every consumer of
    this tensor.
    """

    def __init__(
        self,
        dtype: str,
        shape: collections.abc.Iterable,
        shm_addr: Any,
        offset: int,
        byte_size: int,
        device_id: int,
        owner: Optional["CudaSharedMemoryRegion"] = None,
    ) -> None:
        """Describe a shared-memory range as a DLPack-compatible tensor.

        Args:
            dtype: Triton element datatype stored in the region.
            shape: Tensor dimensions.
            shm_addr: Base address returned by the shared-memory provider.
            offset: Byte offset from `shm_addr` to the tensor data.
            byte_size: Accessible bytes from the region; retained for ownership
                context even though DLPack carries only shape and offset.
            device_id: CUDA device id, or ``-1`` for CPU memory.

        This object does not own or close the memory. Its owner must keep the
        backing region alive until the DLPack consumer releases the tensor.
        """
        self._dtype = dtype
        self._shape = tuple(shape)
        self._shm_addr = shm_addr
        self._offset = offset
        self._byte_size = byte_size
        self._device_id = device_id
        self._owner = owner
        self._owns_cuda_lease = owner is not None
        if owner is not None:
            owner.acquire_capsule_lease()
        if device_id != -1:
            self._dl_device = (_dlpack.DLDeviceType.kDLCUDA, device_id)
        else:
            self._dl_device = (_dlpack.DLDeviceType.kDLCPU, 0)

    def __dlpack__(self, stream=None):
        """Create a DLPack managed tensor for framework consumers.

        Args:
            stream: Consumer CUDA stream, when supplied by the framework.

        Returns:
            Python capsule containing a DLPack managed tensor.
        """
        context = _dlpack.DataViewContext(self._shape)
        if self._owner is not None and self._owns_cuda_lease:
            context._cuda_region = self._owner
            self._owns_cuda_lease = False
        size = ctypes.c_size_t(ctypes.sizeof(_dlpack.DLManagedTensor))
        dl_managed_tensor = _dlpack.DLManagedTensor.from_address(
            ctypes.pythonapi.PyMem_RawMalloc(size)
        )
        dl_managed_tensor.dl_tensor.data = self._shm_addr
        dl_managed_tensor.dl_tensor.device = self._dl_device
        dl_managed_tensor.dl_tensor.dtype = _dlpack.triton_to_dlpack_dtype(self._dtype)
        dl_managed_tensor.dl_tensor.ndim = len(self._shape)
        dl_managed_tensor.dl_tensor.shape = context._shape
        dl_managed_tensor.dl_tensor.strides = context._strides
        dl_managed_tensor.dl_tensor.byte_offset = self._offset
        dl_managed_tensor.manager_ctx = context.as_manager_ctx()
        dl_managed_tensor.deleter = _cuda_managed_tensor_deleter
        return ctypes.pythonapi.PyCapsule_New(
            ctypes.byref(dl_managed_tensor),
            _dlpack.c_str_dltensor,
            _cuda_pycapsule_deleter,
        )

    def __del__(self):
        """Release an unexported CUDA tensor lease when its wrapper is discarded."""
        if self._owns_cuda_lease and self._owner is not None:
            self._owner.release_capsule_lease()
            self._owns_cuda_lease = False

    def __dlpack_device__(self):
        """Return the DLPack device tuple for the shared-memory tensor.

        Returns:
            DLPack device type and device identifier.
        """
        return self._dl_device


def _release_cuda_capsule_lease(managed_tensor_address: int) -> None:
    """Release the CUDA region lease kept in the manager context of a DLPack tensor.

    Args:
        managed_tensor_address: Address of the ``DLManagedTensor``. ctypes
            passes a ``c_void_p`` argument to a callback as a plain integer.
    """
    managed_tensor = _dlpack.DLManagedTensor.from_address(managed_tensor_address)
    context_ptr = ctypes.cast(
        managed_tensor.manager_ctx, ctypes.POINTER(ctypes.py_object)
    )
    context = context_ptr.contents.value
    owner = getattr(context, "_cuda_region", None)
    if owner is not None:
        owner.release_capsule_lease()


@ctypes.CFUNCTYPE(None, ctypes.c_void_p)
def _cuda_managed_tensor_deleter(managed_tensor_address: int) -> None:
    """Release the CUDA lease, then free the tensor with Triton's DLPack cleanup.

    The DLPack consumer calls this when it no longer needs the tensor.

    Args:
        managed_tensor_address: Address of the ``DLManagedTensor``.
    """
    try:
        _release_cuda_capsule_lease(managed_tensor_address)
    finally:
        _dlpack.managed_tensor_deleter(managed_tensor_address)


@ctypes.CFUNCTYPE(None, ctypes.c_void_p)
def _cuda_pycapsule_deleter(capsule_address: int) -> None:
    """Free a DLPack capsule that no consumer took.

    A consumer renames the capsule when it takes the tensor, and then calls the
    tensor's own deleter itself. Only a capsule that still has its original name
    is freed here. Unlike Triton's ``pycapsule_deleter``, this one calls
    ``_cuda_managed_tensor_deleter``, so the CUDA lease is released too.

    Args:
        capsule_address: Address of the ``PyCapsule`` object.
    """
    capsule = ctypes.cast(capsule_address, ctypes.py_object)
    if not ctypes.pythonapi.PyCapsule_IsValid(capsule, _dlpack.c_str_dltensor):
        return
    managed_tensor_address = ctypes.pythonapi.PyCapsule_GetPointer(
        capsule, _dlpack.c_str_dltensor
    )
    _cuda_managed_tensor_deleter(managed_tensor_address)
    ctypes.pythonapi.PyCapsule_SetDestructor(capsule, None)


_CUDA_IPC_HANDLE_SIZE = 64


def _call_cuda_function(cudart: Any, function: Any, *arguments: Any) -> Any:
    """Call one CUDA runtime or driver function and raise on an error result."""
    from cuda.bindings import driver

    result = function(*arguments)
    status = result[0]
    if isinstance(status, cudart.cudaError_t):
        if status != cudart.cudaError_t.cudaSuccess:
            _, error_message = cudart.cudaGetErrorString(status)
            raise RuntimeError(error_message.decode("utf-8"))
    elif isinstance(status, driver.CUresult) and status != driver.CUresult.CUDA_SUCCESS:
        _, error_message = driver.cuGetErrorString(status)
        raise RuntimeError(error_message.decode("utf-8"))
    if len(result) == 1:
        return None
    if len(result) == 2:
        return result[1]
    return result[1:]


def _get_cuda_context(cudart: Any) -> Any:
    """Return the CUDA context currently bound to this thread."""
    from cuda.bindings import driver

    return _call_cuda_function(cudart, driver.cuCtxGetCurrent)


def _restore_cuda_context(cudart: Any, context: Any) -> None:
    """Restore the CUDA context that was current before an IPC operation."""
    from cuda.bindings import driver

    _call_cuda_function(cudart, driver.cuCtxSetCurrent, context)


def _get_cuda_runtime_helpers():
    """Import CUDA helpers lazily so system-memory-only deployments need no CUDA."""
    import cuda.bindings.runtime as cudart

    def call_cuda_function(function: Any, *arguments: Any) -> Any:
        return _call_cuda_function(cudart, function, *arguments)

    def get_cuda_context() -> Any:
        return _get_cuda_context(cudart)

    def restore_cuda_context(context: Any) -> None:
        _restore_cuda_context(cudart, context)

    return cudart, call_cuda_function, get_cuda_context, restore_cuda_context


def open_cuda_shared_memory_region(
    raw_handle: bytes, device_id: int
) -> tuple[Any, Any]:
    """Open a CUDA IPC handle and map it on a device.

    Args:
        raw_handle: Raw or base64-encoded CUDA IPC handle.
        device_id: CUDA device that owns the allocation.

    Returns:
        CUDA IPC handle object and mapped base address.

    Raises:
        ValueError: If the IPC handle has an invalid size or encoding.
    """
    cudart, call_cuda_function, get_cuda_context, restore_cuda_context = (
        _get_cuda_runtime_helpers()
    )
    cuda_handle = cudart.cudaIpcMemHandle_t()
    expected_size = _CUDA_IPC_HANDLE_SIZE
    decoded_handle = _normalize_cuda_ipc_handle(raw_handle, expected_size)
    if len(decoded_handle) != expected_size:
        raise ValueError(
            "Invalid CUDA IPC handle size: "
            f"expected {expected_size}, got {len(decoded_handle)}"
        )
    ctypes.memmove(cuda_handle.getPtr(), decoded_handle, expected_size)

    previous_context = None
    try:
        previous_context = get_cuda_context()
        call_cuda_function(cudart.cudaSetDevice, device_id)
        base_addr = call_cuda_function(
            cudart.cudaIpcOpenMemHandle,
            cuda_handle,
            getattr(cudart, "cudaIpcMemLazyEnablePeerAccess", 1),
        )
    finally:
        if previous_context is not None:
            restore_cuda_context(previous_context)
    return cuda_handle, base_addr


def _normalize_cuda_ipc_handle(raw_handle: bytes, expected_size: int) -> bytes:
    """Accept either raw or base64-encoded CUDA IPC handles from gRPC clients."""
    if len(raw_handle) == expected_size:
        return raw_handle

    import base64

    padded_handle = raw_handle + (b"=" * (-len(raw_handle) % 4))
    try:
        decoded_handle = base64.b64decode(padded_handle, validate=True)
    except Exception as exc:
        raise ValueError(
            "Invalid CUDA IPC handle payload: expected raw bytes from gRPC "
            "or a base64-encoded handle"
        ) from exc

    return decoded_handle


def close_cuda_shared_memory_region(base_addr: Any, device_id: int) -> None:
    """Close a CUDA IPC mapping while preserving the active device.

    Args:
        base_addr: Base address returned when the IPC handle was opened.
        device_id: CUDA device that owns the mapping.
    """
    cudart, call_cuda_function, get_cuda_context, restore_cuda_context = (
        _get_cuda_runtime_helpers()
    )
    previous_context = None
    try:
        previous_context = get_cuda_context()
        call_cuda_function(cudart.cudaSetDevice, device_id)
        call_cuda_function(cudart.cudaIpcCloseMemHandle, base_addr)
    finally:
        if previous_context is not None:
            restore_cuda_context(previous_context)


def cuda_allocation_size(base_addr: Any, device_id: int) -> int:
    """Return the size of the CUDA allocation containing ``base_addr``."""
    from cuda.bindings import driver

    cudart, call_cuda_function, get_cuda_context, restore_cuda_context = (
        _get_cuda_runtime_helpers()
    )
    previous_context = None
    try:
        previous_context = get_cuda_context()
        call_cuda_function(cudart.cudaSetDevice, device_id)
        result, _, allocation_size = driver.cuMemGetAddressRange(
            driver.CUdeviceptr(base_addr)
        )
        if result != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError("Unable to query CUDA IPC allocation range")
        return int(allocation_size)
    finally:
        if previous_context is not None:
            restore_cuda_context(previous_context)


def read_cuda_shared_memory_region(
    base_addr: Any, device_id: int, offset: int, size: int
) -> bytes:
    """Copy a byte range from CUDA IPC memory into host memory.

    Args:
        base_addr: Base address of the CUDA IPC mapping.
        device_id: CUDA device that owns the mapping.
        offset: Byte offset from `base_addr`.
        size: Number of bytes to copy.

    Returns:
        Copied host-memory bytes.
    """
    cudart, call_cuda_function, get_cuda_context, restore_cuda_context = (
        _get_cuda_runtime_helpers()
    )
    previous_context = None
    try:
        previous_context = get_cuda_context()
        call_cuda_function(cudart.cudaSetDevice, device_id)
        host_buffer = (ctypes.c_byte * size)()
        call_cuda_function(
            cudart.cudaMemcpy,
            host_buffer,
            base_addr + offset,
            size,
            cudart.cudaMemcpyKind.cudaMemcpyDefault,
        )
        return bytes(host_buffer)
    finally:
        if previous_context is not None:
            restore_cuda_context(previous_context)


def write_cuda_shared_memory_region(
    base_addr: Any, device_id: int, offset: int, payload: bytes
) -> None:
    """Copy a host payload into CUDA IPC memory, and wait until it has arrived.

    A copy from pageable host memory may return once the data is staged, before
    it reaches the device. The client reads the region as soon as it gets the
    response, so the copy must be complete first: the default stream, on which
    ``cudaMemcpy`` runs, is synchronized after the copy.

    Args:
        base_addr: Base address of the CUDA IPC mapping.
        device_id: CUDA device that owns the mapping.
        offset: Byte offset from `base_addr`.
        payload: Host bytes to copy into the mapping.
    """
    cudart, call_cuda_function, get_cuda_context, restore_cuda_context = (
        _get_cuda_runtime_helpers()
    )
    previous_context = None
    try:
        previous_context = get_cuda_context()
        call_cuda_function(cudart.cudaSetDevice, device_id)
        host_buffer = ctypes.create_string_buffer(payload, len(payload))
        call_cuda_function(
            cudart.cudaMemcpy,
            base_addr + offset,
            host_buffer,
            len(payload),
            cudart.cudaMemcpyKind.cudaMemcpyDefault,
        )
        call_cuda_function(cudart.cudaStreamSynchronize, 0)
    finally:
        if previous_context is not None:
            restore_cuda_context(previous_context)


@dataclass
class SystemSharedMemoryRegion:
    """Describe a registered POSIX shared-memory range.

    ``read``, ``write`` and ``close`` take the region's lock, so a region that
    is unregistered while a request copies data is closed after the copy.

    Parameters:
        name: Client-visible region name.
        key: POSIX shared-memory key used to open the region.
        offset: First byte of the registered range within the shared-memory object.
        byte_size: Size of the registered range in bytes.
        handle: Open shared-memory object and its mapping.
    """
    name: str
    key: str
    offset: int
    byte_size: int
    handle: _MmapRegionHandle
    _closed: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def _check_open(self) -> None:
        """Refuse a use of the region after it was closed.

        Raises:
            ValueError: If the region is closed.
        """
        if self._closed:
            raise ValueError(f"Shared memory region is closed: {self.name}")

    def read(self, offset: int, size: int) -> bytearray:
        """Copy a bounds-checked byte range out of the region.

        Args:
            offset: Byte offset relative to the registered range.
            size: Number of bytes to read.

        Returns:
            A copy of the requested bytes, which stays valid after the region
            is closed.

        Raises:
            ValueError: If the requested range is outside the registration, or
                the region is closed.
        """
        start = self.offset + offset
        end = start + size
        if start < self.offset or end > self.offset + self.byte_size:
            raise ValueError(
                f"Shared memory read outside registered region {self.name}"
            )
        with self._lock:
            self._check_open()
            return bytearray(self.handle.buf[start:end])

    def write(self, offset: int, payload: bytes) -> None:
        """Write bytes to a bounds-checked range in the region.

        Args:
            offset: Byte offset relative to the registered range.
            payload: Bytes to write.

        Raises:
            ValueError: If the payload would extend outside the registration, or
                the region is closed.
        """
        start = self.offset + offset
        end = start + len(payload)
        if start < self.offset or end > self.offset + self.byte_size:
            raise ValueError(
                f"Shared memory write outside registered region {self.name}"
            )
        with self._lock:
            self._check_open()
            self.handle.buf[start:end] = payload

    def close(self) -> None:
        """Close the underlying shared-memory handle, after a running read or write."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self.handle.close()


class _MmapRegionHandle:
    """Own a client's POSIX shared-memory object opened by the server: its descriptor and mapping.

    The object is opened with ``os.open`` and ``mmap`` instead of
    ``multiprocessing.shared_memory.SharedMemory``: before Python 3.13 that class
    registers even an attached segment with the resource tracker, which deletes
    the segment when the server process ends, although it belongs to the client.
    """

    def __init__(self, fd: int, buffer: mmap.mmap, size: int) -> None:
        """Keep ownership of a mapping and its open file descriptor.

        Args:
            fd: Descriptor for the POSIX shared-memory file.
            buffer: Writable mapping of the registered bytes.
            size: Total byte size of the backing shared-memory object.

        :meth:`close` closes both resources, including the descriptor if closing the
        mapping raises.
        """
        self._fd = fd
        self.buf = buffer
        self.size = size

    def close(self) -> None:
        try:
            self.buf.close()
        finally:
            os.close(self._fd)


@dataclass
class CudaSharedMemoryRegion:
    """Describe a registered CUDA IPC memory range.

    Every use of the mapping holds a lease: an exported DLPack tensor until its
    consumer frees it, and ``read`` and ``write`` while they copy. ``close``
    retires the region, and the mapping is closed when the last lease ends.

    Parameters:
        name: Client-visible region name.
        raw_handle: Raw or encoded CUDA IPC handle supplied by the client.
        device_id: CUDA device that owns the allocation.
        byte_size: Size of the registered range in bytes.
        cuda_handle: Open CUDA IPC handle object.
        base_addr: Base address of the mapped CUDA allocation.
    """
    name: str
    raw_handle: bytes
    device_id: int
    byte_size: int
    cuda_handle: Any
    base_addr: Any
    _retired: bool = field(default=False, init=False)
    _capsule_leases: int = field(default=0, init=False)
    _closed: bool = field(default=False, init=False)
    _lease_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def read(self, offset: int, size: int) -> bytes:
        """Copy a bounds-checked byte range from CUDA memory.

        Args:
            offset: Byte offset relative to the registered range.
            size: Number of bytes to copy.

        Returns:
            Copied host-memory bytes.

        Raises:
            ValueError: If the requested range is outside the registration.
            RuntimeError: If the region is retired.
        """
        if offset < 0 or size < 0 or offset + size > self.byte_size:
            raise ValueError(
                f"Shared memory read outside registered region {self.name}"
            )
        self.acquire_capsule_lease()
        try:
            return read_cuda_shared_memory_region(
                self.base_addr, self.device_id, offset, size
            )
        finally:
            self.release_capsule_lease()

    def write(self, offset: int, payload: bytes) -> None:
        """Copy host bytes into a bounds-checked CUDA-memory range.

        Args:
            offset: Byte offset relative to the registered range.
            payload: Host bytes to copy.

        Raises:
            ValueError: If the payload would extend outside the registration.
            RuntimeError: If the region is retired.
        """
        if offset < 0 or offset + len(payload) > self.byte_size:
            raise ValueError(
                f"Shared memory write outside registered region {self.name}"
            )
        self.acquire_capsule_lease()
        try:
            write_cuda_shared_memory_region(self.base_addr, self.device_id, offset, payload)
        finally:
            self.release_capsule_lease()

    def as_tensor(
        self,
        datatype: str,
        shape: Sequence[int],
        offset: int = 0,
        byte_size: Optional[int] = None,
    ) -> SharedMemoryTensor:
        """Create a DLPack view over a checked CUDA-memory allocation.

        Args:
            datatype: Triton datatype stored in the allocation.
            shape: Dimensions of the tensor view.
            offset: Byte offset relative to the registered range.
            byte_size: Size of the client-selected allocation.

        Returns:
            Non-owning DLPack tensor view.

        Raises:
            ValueError: If the allocation exceeds the registered CUDA-memory
                range, the shape has a negative dimension, or the tensor's size
                differs from `byte_size`.
        """
        if self._retired:
            raise ValueError(f"CUDA shared memory region is retired: {self.name}")
        if offset < 0 or offset > self.byte_size:
            raise ValueError(
                f"Shared memory tensor offset outside registered region {self.name}"
            )
        if byte_size is None:
            raise ValueError("shared_memory_byte_size must be provided")
        if byte_size < 0 or byte_size > self.byte_size - offset:
            raise ValueError(
                f"Shared memory tensor outside registered region {self.name}"
            )

        if any(int(dim) < 0 for dim in shape):
            raise ValueError(
                "Shared memory tensor shape must not contain negative dimensions"
            )
        item_count = math.prod(int(dim) for dim in shape)
        required_size = item_count * triton_dtype_to_numpy(datatype).itemsize
        if required_size != byte_size:
            raise ValueError(
                f"Shared memory tensor of {required_size} bytes does not match the "
                f"requested allocation of {byte_size} bytes in region {self.name}"
            )
        return SharedMemoryTensor(
            datatype,
            shape,
            self.base_addr,
            offset,
            byte_size,
            self.device_id,
            self,
        )

    def close(self) -> None:
        """Retire a CUDA mapping and close it after exported capsules release."""
        with self._lease_lock:
            self._retired = True
            self._close_if_unused()

    def acquire_capsule_lease(self) -> None:
        """Keep the CUDA mapping open while a capsule, a read or a write uses it."""
        with self._lease_lock:
            if self._retired:
                raise RuntimeError(f"CUDA shared memory region is retired: {self.name}")
            self._capsule_leases += 1

    def release_capsule_lease(self) -> None:
        """End one lease; close the mapping if it is retired and no lease is left."""
        with self._lease_lock:
            self._capsule_leases -= 1
            self._close_if_unused()

    def _close_if_unused(self) -> None:
        if self._retired and not self._capsule_leases and not self._closed:
            close_cuda_shared_memory_region(self.base_addr, self.device_id)
            self._closed = True


MemoryRegion = SystemSharedMemoryRegion | CudaSharedMemoryRegion


@dataclass
class RequestedOutput:
    """A client-selected output and its optional destination memory allocation.

    ``shared_memory_region`` is ``None`` when the source should return the
    serialized output inline in ``ModelInferResponse.raw_output_contents``.

    Parameters:
        name: Name of the requested model output.
        shared_memory_region: Destination region name, or `None` for inline data.
        shared_memory_offset: Byte offset within the destination region.
        shared_memory_byte_size: Maximum bytes allocated by the client.
    """

    name: str
    shared_memory_region: Optional[str] = None
    shared_memory_offset: int = 0
    shared_memory_byte_size: Optional[int] = None


@dataclass
class ParsedInferRequest:
    """Sink-facing representation of a validated ``ModelInfer`` request.

    ``inputs`` contains decoded NumPy arrays, except numeric CUDA shared-memory
    inputs, which are DLPack providers. ``grpc_request_id`` is retained separately
    because sinks may assign a different application-level ``request_id``.

    Parameters:
        request_id: Request identifier available to the application sink.
        model_name: Name of the requested Triton model.
        model_version: Requested model version or compatibility default.
        inputs: Decoded input tensors keyed by input name.
        input_datatypes: Triton datatype names keyed by input name.
        requested_outputs: Outputs selected by the client.
        parameters: Decoded request parameters.
        grpc_request_id: Original gRPC request identifier.
    """

    request_id: str
    model_name: str
    model_version: str
    inputs: Dict[str, Any]
    input_datatypes: Dict[str, str]
    requested_outputs: List[RequestedOutput]
    parameters: Dict[str, Any] = field(default_factory=dict)
    grpc_request_id: str = ""
    shared_memory_principal: Optional[str] = None


@dataclass
class PreparedOutputTensor:
    """Describe one sink-produced tensor for response serialization.

    Parameters:
        name: Output tensor name.
        array: NumPy-compatible output values.
        datatype: Triton datatype used for serialization.
        shared_memory_region: Optional output destination selected by the sink.
        shared_memory_offset: Byte offset within that destination.
        shared_memory_byte_size: Maximum bytes available at that destination.
    """

    name: str
    array: np.ndarray
    datatype: str
    shared_memory_region: Optional[str] = None
    shared_memory_offset: int = 0
    shared_memory_byte_size: Optional[int] = None


@dataclass
class PreparedInferResponse:
    """Sink-produced response consumed by the source to complete a gRPC request.

    ``requested_outputs`` preserves each output's memory destination from the
    original request; the source uses it when choosing inline versus shared-memory
    response delivery.

    Parameters:
        model_name: Name of the model that produced the response.
        model_version: Version of the model that produced the response.
        request_id: Identifier returned to the gRPC client.
        outputs: Serialized-output descriptions produced by a sink.
        parameters: Response parameters to expose to the client.
        requested_outputs: Client-selected output destinations keyed by name.
    """

    model_name: str
    model_version: str
    request_id: str
    outputs: List[PreparedOutputTensor]
    parameters: Dict[str, Any] = field(default_factory=dict)
    requested_outputs: Dict[str, RequestedOutput] = field(default_factory=dict)


def build_empty_outputs(
    requested_outputs: Sequence[RequestedOutput],
    model_outputs: Sequence[Dict[str, Any]],
    metadata_output_name: Optional[str] = None,
) -> List[PreparedOutputTensor]:
    """Build empty output tensors for a client request.

    Args:
        requested_outputs: Outputs selected by the client.
        model_outputs: Declared output metadata for the model.
        metadata_output_name: Optional metadata output that receives an empty
            detections payload instead of a numeric array.

    Returns:
        Empty tensors for requested outputs with known model metadata.
    """
    output_signatures = {output["name"]: output for output in model_outputs}
    empty_outputs: List[PreparedOutputTensor] = []

    for requested in requested_outputs:
        if requested.name == metadata_output_name:
            empty_outputs.append(
                PreparedOutputTensor(
                    name=requested.name,
                    array=np.asarray([b'{"detections":[]}'], dtype=np.object_),
                    datatype="BYTES",
                    shared_memory_region=requested.shared_memory_region,
                    shared_memory_offset=requested.shared_memory_offset,
                    shared_memory_byte_size=requested.shared_memory_byte_size,
                )
            )
            continue

        signature = output_signatures.get(requested.name)
        if signature is None:
            logger.warning(
                "Missing output signature for empty Triton response output %s; skipping",
                requested.name,
            )
            continue

        datatype = signature["datatype"]
        empty_outputs.append(
            PreparedOutputTensor(
                name=requested.name,
                array=np.empty(
                    _empty_output_shape(signature["shape"]),
                    dtype=triton_dtype_to_numpy(datatype),
                ),
                datatype=datatype,
                shared_memory_region=requested.shared_memory_region,
                shared_memory_offset=requested.shared_memory_offset,
                shared_memory_byte_size=requested.shared_memory_byte_size,
            )
        )

    return empty_outputs


def _empty_output_shape(shape: Sequence[int]) -> tuple[int, ...]:
    """Choose a valid empty shape while preserving fixed output dimensions."""
    if not shape:
        return (0,)
    empty_shape = [0 if dim < 0 else dim for dim in shape]
    if all(dim >= 0 for dim in shape):
        empty_shape[0] = 0
    return tuple(empty_shape)


@dataclass
class PendingRequest:
    """Source-owned request record that synchronizes the gRPC handler and sink.

    The source waits on ``done``. A sink must set either ``response`` through
    ``resolve`` or ``error`` through ``reject`` before setting that event.

    Parameters:
        source_id: Monotonic identifier assigned by the source runtime.
        request: Parsed request awaiting a sink result.
        done: Event set after the request is resolved or rejected.
        response: Sink-produced response, when resolved.
        error: Sink exception, when rejected.
    """

    source_id: int
    request: ParsedInferRequest
    done: threading.Event = field(default_factory=threading.Event)
    response: Optional[PreparedInferResponse] = None
    error: Optional[BaseException] = None
    cancelled: threading.Event = field(default_factory=threading.Event)


@dataclass
class PendingRequestContext:
    """Describe request data needed by a sink outside the source process.

    Parameters:
        requested_outputs: Outputs selected by the client.
        model_name: Requested model name.
        model_version: Requested model version.
        grpc_request_id: Original gRPC request identifier.
        model_outputs: Declared output metadata needed to build empty responses.
    """

    requested_outputs: List[RequestedOutput]
    model_name: str
    model_version: str
    grpc_request_id: str
    model_outputs: List[Dict[str, Any]]


class TritonServerState:
    """Coordinate pending RPCs, model metadata, and shared-memory regions.

    A source-side gRPC handler enqueues work here, while an application sink
    dequeues it and resolves or rejects the pending request.
    """

    def __init__(self, name: str = "triton", max_pending_requests: int = 64):
        """Initialize empty runtime state for one named compatibility server.

        Args:
            name: Process-local server identifier and IPC-service namespace.
            max_pending_requests: Maximum inference requests retained while sinks
                process work.

        Requests receive monotonically increasing source ids and remain in the
        pending map until the gRPC handler consumes their response. Memory regions
        and the optional request service are owned by this state instance.
        """
        if max_pending_requests <= 0:
            raise ValueError("max_pending_requests must be positive")

        self._name = name
        self._max_pending_requests = max_pending_requests
        self._sink_ready = False
        self._queue: "queue.Queue[int]" = queue.Queue()
        self._pending: Dict[int, PendingRequest] = {}
        self._regions: Dict[str, Dict[str, SystemSharedMemoryRegion]] = {}
        self._cuda_regions: Dict[str, Dict[str, CudaSharedMemoryRegion]] = {}
        self._counter = 0
        self._lock = threading.Lock()
        # Guards _regions and _cuda_regions. Regions are opened and closed outside it.
        self._regions_lock = threading.Lock()
        self._request_contexts: Dict[int, PendingRequestContext] = {}
        self._request_service: Optional[TritonRequestService] = None
        self._request_service_discovery: Optional[TritonRequestServiceDiscovery] = None
        self.model_inputs: List[Dict[str, Any]] = []
        self.model_outputs: List[Dict[str, Any]] = []

    def start_request_service(self) -> RequestServiceCredentials:
        """Start the IPC service used by sink processes.

        The method is idempotent; later calls return the same credentials. Pass
        the returned opaque capability only to trusted sink processes.

        Returns:
            Credentials required to use the request service.
        """
        if self._request_service is None:
            self._request_service = TritonRequestService(self._name, self)
        return self._request_service.credentials

    def start_request_service_discovery(self) -> None:
        """Publish this state's generated request-service credentials locally."""
        if self._request_service_discovery is None:
            self._request_service_discovery = TritonRequestServiceDiscovery(
                self._name, self.start_request_service()
            )

    @property
    def sink_ready(self) -> bool:
        """Return whether a sink is able to process queued inference requests."""
        with self._lock:
            return self._sink_ready

    def set_sink_ready(self, ready: bool) -> None:
        """Update the readiness reported for the request-processing sink.

        Args:
            ready: ``True`` only while a sink is available to dequeue and resolve
                requests for this state.
        """
        with self._lock:
            self._sink_ready = ready

    def regions(self, principal: str) -> Dict[str, MemoryRegion]:
        with self._regions_lock:
            return {
                **self._regions.get(principal, {}),
                **self._cuda_regions.get(principal, {}),
            }

    def system_regions(self, principal: str) -> Dict[str, SystemSharedMemoryRegion]:
        with self._regions_lock:
            return dict(self._regions.get(principal, {}))

    def cuda_regions(self, principal: str) -> Dict[str, CudaSharedMemoryRegion]:
        with self._regions_lock:
            return dict(self._cuda_regions.get(principal, {}))

    def next_source_id(self) -> int:
        """Allocate the next monotonic source-side request identifier.

        Returns:
            Identifier unique within this runtime instance.
        """
        with self._lock:
            self._counter += 1
            return self._counter

    def enqueue(self, request: ParsedInferRequest) -> PendingRequest:
        """Queue a parsed request for a sink and retain its completion state.

        Args:
            request: Parsed request received from the gRPC handler.

        Returns:
            Source-owned pending record that the handler waits on.
        """
        pending = PendingRequest(self.next_source_id(), request)
        with self._lock:
            if len(self._pending) >= self._max_pending_requests:
                raise RuntimeError("Too many pending inference requests")
            self._pending[pending.source_id] = pending
            # The IPC service exposes only this serializable subset to sink processes.
            self._request_contexts[pending.source_id] = PendingRequestContext(
                requested_outputs=list(request.requested_outputs),
                model_name=request.model_name,
                model_version=request.model_version,
                grpc_request_id=request.grpc_request_id,
                model_outputs=[dict(tensor_meta) for tensor_meta in self.model_outputs],
            )
        self._queue.put(pending.source_id)
        return pending

    def dequeue(self, timeout: Optional[float] = None) -> PendingRequest:
        """Retrieve the next request for a sink.

        Args:
            timeout: Maximum seconds to wait, or `None` to wait indefinitely.

        Returns:
            Next pending request in queue order.

        Raises:
            queue.Empty: If no request arrives before `timeout` expires.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                source_id = self._queue.get_nowait()
            else:
                source_id = self._queue.get(timeout=remaining)
            try:
                pending = self.get_pending(source_id)
            except KeyError:
                continue
            if not pending.cancelled.is_set():
                return pending

    def get_pending(self, source_id: int) -> PendingRequest:
        """Retrieve a pending request by its source identifier.

        Args:
            source_id: Identifier assigned when the request was enqueued.

        Returns:
            Matching pending request.

        Raises:
            KeyError: If the request is no longer pending.
        """
        with self._lock:
            return self._pending[source_id]

    def get_pending_context(self, source_id: int) -> PendingRequestContext:
        """Retrieve serializable context for a pending request.

        Args:
            source_id: Identifier assigned when the request was enqueued.

        Returns:
            Context required by an out-of-process sink.

        Raises:
            KeyError: If the request is no longer pending.
        """
        with self._lock:
            return self._request_contexts[source_id]

    def resolve(self, source_id: int, response: PreparedInferResponse) -> bool:
        """Store a sink response and wake the waiting gRPC handler.

        Args:
            source_id: Identifier assigned when the request was enqueued.
            response: Prepared response that completes the request.

        Returns:
            ``True`` when the request was waiting; ``False`` when it is no longer
            pending (it timed out, was cancelled, or the state was closed).
        """
        try:
            pending = self.get_pending(source_id)
        except KeyError:
            return False
        pending.response = response
        pending.done.set()
        return True

    def reject(self, source_id: int, error: BaseException) -> bool:
        """Store a sink failure and wake the waiting gRPC handler.

        Args:
            source_id: Identifier assigned when the request was enqueued.
            error: Exception raised while processing the request.

        Returns:
            ``True`` when the request was waiting; ``False`` when it is no longer
            pending (it timed out, was cancelled, or the state was closed).
        """
        try:
            pending = self.get_pending(source_id)
        except KeyError:
            return False
        pending.error = error
        pending.done.set()
        return True

    def pop_pending(self, source_id: int) -> PendingRequest:
        """Remove a completed request and its IPC context.

        Args:
            source_id: Identifier assigned when the request was enqueued.

        Returns:
            Removed pending request.

        Raises:
            KeyError: If the request is no longer pending.
        """
        with self._lock:
            pending = self._pending.pop(source_id)
            del self._request_contexts[source_id]
        return pending

    def cancel_pending(self, source_id: int) -> PendingRequest:
        """Discard a request that can no longer return a client response.

        Args:
            source_id: Identifier assigned to the pending request.

        Returns:
            The discarded pending request.

        Raises:
            KeyError: If the request is no longer pending.
        """
        with self._lock:
            pending = self._pending.pop(source_id)
            del self._request_contexts[source_id]
            pending.cancelled.set()
        return pending

    def close(self) -> None:
        """Release resources owned by this runtime state.

        Pending requests are cancelled so queued sinks skip them. Registered
        shared-memory mappings and the optional request service are closed.
        """
        if self._request_service_discovery is not None:
            self._request_service_discovery.close()
            self._request_service_discovery = None
        if self._request_service is not None:
            self._request_service.close()
            self._request_service = None
        with self._lock:
            pending_requests = list(self._pending.values())
            self._pending.clear()
            self._request_contexts.clear()
            self._sink_ready = False
        for pending in pending_requests:
            pending.cancelled.set()
            pending.done.set()
        with self._regions_lock:
            principals = set(self._regions) | set(self._cuda_regions)
        for principal in principals:
            self.unregister_region(principal)
            self.unregister_cuda_region(principal)
        self.model_inputs.clear()
        self.model_outputs.clear()

    def set_model_metadata(
        self,
        model_inputs: Sequence[Dict[str, Any]],
        model_outputs: Sequence[Dict[str, Any]],
    ) -> None:
        """Store copies of the model signature used by this runtime.

        Args:
            model_inputs: Input metadata advertised to Triton clients.
            model_outputs: Output metadata advertised to Triton clients and sinks.
        """
        self.model_inputs = [dict(tensor_meta) for tensor_meta in model_inputs]
        self.model_outputs = [dict(tensor_meta) for tensor_meta in model_outputs]

    def register_region(
        self, principal: str, name: str, key: str, offset: int, byte_size: int
    ) -> None:
        """Open and register a POSIX shared-memory range.

        Args:
            name: Client-visible name assigned to the registration.
            key: POSIX shared-memory key to open.
            offset: First byte of the registered range.
            byte_size: Size of the registered range in bytes.

        Raises:
            ValueError: If `name` is already registered as CUDA memory, `key` is
                not a POSIX shared-memory name, or the requested range is outside
                the backing object.
            FileNotFoundError: If the shared-memory object cannot be opened.
        """
        normalized_key = key.lstrip("/")
        handle = self._open_system_shared_memory_region(
            normalized_key, offset, byte_size
        )
        try:
            self._validate_system_memory_range(handle, offset, byte_size)
            with self._regions_lock:
                if name in self._cuda_regions.get(principal, {}):
                    raise ValueError(
                        f"CUDA shared memory region already registered: {name}"
                    )
                regions = self._regions.setdefault(principal, {})
                previous = regions.get(name)
                regions[name] = SystemSharedMemoryRegion(
                    name, key, offset, byte_size, handle
                )
        except Exception:
            handle.close()
            raise
        if previous is not None:
            previous.close()

    @staticmethod
    def _validate_system_memory_range(handle: Any, offset: int, byte_size: int) -> None:
        """Ensure a registered range lies within its backing shared-memory object."""
        if offset < 0 or byte_size < 0:
            raise ValueError("Shared memory offset and byte size must not be negative")
        backing_size = getattr(handle, "size", None)
        if backing_size is None:
            backing_size = len(handle.buf)
        if offset + byte_size > backing_size:
            raise ValueError("Shared memory registration exceeds the backing object")

    @staticmethod
    def _open_system_shared_memory_region(
        name: str, offset: int, byte_size: int
    ) -> _MmapRegionHandle:
        """Open and map a client's POSIX shared-memory object.

        Args:
            name: POSIX shared-memory name without the leading slash.
            offset: First byte of the registered range.
            byte_size: Size of the registered range in bytes.

        Returns:
            The open object, mapped up to the end of the registered range.

        Raises:
            ValueError: If `name` is not a POSIX shared-memory name (empty, ``.``,
                ``..``, or containing ``/`` or a NUL byte), or the range is
                outside the object.
            FileNotFoundError: If no shared-memory object has that name.
        """
        if name in ("", ".", "..") or "/" in name or "\0" in name:
            raise ValueError(f"Invalid POSIX shared memory key: {name!r}")
        # The POSIX shared-memory directory, not a temporary file.
        fd = os.open(os.path.join("/dev/shm", name), os.O_RDWR)  # noqa: S108
        try:
            backing_size = os.fstat(fd).st_size
            if offset < 0 or byte_size < 0 or offset + byte_size > backing_size:
                raise ValueError("Shared memory registration exceeds the backing object")
            buffer = mmap.mmap(fd, offset + byte_size, access=mmap.ACCESS_WRITE)
        except Exception:
            os.close(fd)
            raise
        return _MmapRegionHandle(fd, buffer, backing_size)

    def register_cuda_region(
        self, principal: str, name: str, raw_handle: bytes, device_id: int, byte_size: int
    ) -> None:
        """Open and register a CUDA IPC memory range.

        Args:
            name: Client-visible name assigned to the registration.
            raw_handle: Raw or encoded CUDA IPC handle.
            device_id: CUDA device that owns the allocation.
            byte_size: Size of the registered range in bytes.

        Raises:
            ValueError: If `name` is already registered as system memory or the
                CUDA IPC handle or byte size is invalid.
        """
        if byte_size < 0:
            raise ValueError("CUDA shared memory byte size must not be negative")
        cuda_handle, base_addr = open_cuda_shared_memory_region(raw_handle, device_id)
        try:
            allocation_size = cuda_allocation_size(base_addr, device_id)
            if byte_size > allocation_size:
                raise ValueError(
                    "CUDA shared memory registration exceeds the allocation"
                )
            with self._regions_lock:
                if name in self._regions.get(principal, {}):
                    raise ValueError(
                        f"System shared memory region already registered: {name}"
                    )
                regions = self._cuda_regions.setdefault(principal, {})
                previous = regions.get(name)
                regions[name] = CudaSharedMemoryRegion(
                    name=name,
                    raw_handle=raw_handle,
                    device_id=device_id,
                    byte_size=byte_size,
                    cuda_handle=cuda_handle,
                    base_addr=base_addr,
                )
        except Exception:
            close_cuda_shared_memory_region(base_addr, device_id)
            raise
        if previous is not None:
            previous.close()

    def unregister_region(self, principal: str, name: Optional[str] = None) -> None:
        """Close one system-memory region or every system-memory region.

        Args:
            name: Region name to remove, or `None` to remove every system region.
        """
        with self._regions_lock:
            if name:
                removed = [self._regions.get(principal, {}).pop(name, None)]
            else:
                removed = list(self._regions.pop(principal, {}).values())
        for region in removed:
            if region is not None:
                region.close()

    def unregister_cuda_region(self, principal: str, name: Optional[str] = None) -> None:
        """Close one CUDA-memory region or every CUDA-memory region.

        Args:
            name: Region name to remove, or `None` to remove every CUDA region.
        """
        with self._regions_lock:
            if name:
                removed = [self._cuda_regions.get(principal, {}).pop(name, None)]
            else:
                removed = list(self._cuda_regions.pop(principal, {}).values())
        for region in removed:
            if region is not None:
                region.close()

    def system_shared_memory_status(
        self, principal: str, name: Optional[str] = None
    ) -> Dict[str, SystemSharedMemoryRegion]:
        """Return registered system-memory regions.

        Args:
            name: Region name to retrieve, or `None` to retrieve every region.

        Returns:
            Copy of the matching region mapping.
        """
        regions = self.system_regions(principal)
        if name is None:
            return regions
        if name not in regions:
            return {}
        return {name: regions[name]}

    def cuda_status(
        self, principal: str, name: Optional[str] = None
    ) -> Dict[str, CudaSharedMemoryRegion]:
        """Return registered CUDA-memory regions.

        Args:
            name: Region name to retrieve, or `None` to retrieve every region.

        Returns:
            Copy of the matching region mapping.
        """
        regions = self.cuda_regions(principal)
        if name is None:
            return regions
        if name not in regions:
            return {}
        return {name: regions[name]}


_SERVER_STATES: Dict[str, TritonServerState] = {}
_SERVER_STATES_LOCK = threading.Lock()


def get_server_state(name: str) -> TritonServerState:
    """Retrieve process-local runtime state for a named server.

    Args:
        name: Runtime name shared by the gRPC source and in-process sinks.

    Returns:
        Existing state for `name`, or a newly created state.
    """
    with _SERVER_STATES_LOCK:
        if name not in _SERVER_STATES:
            _SERVER_STATES[name] = TritonServerState(name)
        return _SERVER_STATES[name]


def remove_server_state(name: str, state: TritonServerState) -> None:
    """Remove ``state`` from the process-local server-state registry.

    Args:
        name: Runtime name to remove.
        state: Expected state instance, preventing removal of a replacement.
    """
    with _SERVER_STATES_LOCK:
        if _SERVER_STATES.get(name) is state:
            del _SERVER_STATES[name]
