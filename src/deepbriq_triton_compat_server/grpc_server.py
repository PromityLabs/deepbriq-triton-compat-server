"""gRPC implementation of the subset of Triton's inference API we support.

Protocol source
---------------
The wire protocol is not defined in this repository. ``tritonclient[grpc,cuda]``
installs Triton's generated protobuf modules: ``tritonclient.grpc.service_pb2``
contains request and response message classes, while
``tritonclient.grpc.service_pb2_grpc`` contains the generated gRPC service
registration helper. ``TritonCompatGrpcServer`` registers this module's
``_TritonInferenceServicer`` with that helper, allowing standard Triton gRPC
clients to call it without a custom client or protocol definition.

The generated service determines the PascalCase method names in this module.
Do not rename them: gRPC dispatches RPCs such as ``ModelInfer`` by their schema
names, not by local Python conventions. We implement inference, server/model
metadata and readiness, and system/CUDA shared-memory RPCs. The remaining
generated RPCs explicitly return ``UNIMPLEMENTED``.

The compatibility server has two roles. This module is the *source*: it owns the
client's gRPC connection, validates and decodes ``ModelInfer`` requests, and
waits for a result. A configured sink consumes the corresponding pending request
from :mod:`deepbriq_triton_compat_server.runtime`, performs the application-specific
inference, and resolves or rejects it. The sink may run in this process or use
the request service to complete work from another process.

This module deliberately contains protocol translation rather than inference
logic. Add Triton RPC handling here; add request state, tensor conversion, or
shared-memory mechanics to ``runtime.py``.
"""

from __future__ import annotations

from concurrent import futures
import ipaddress
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import grpc
from google.protobuf import text_format

from . import __version__
from .runtime import (
    ParsedInferRequest,
    RequestedOutput,
    encode_triton_bytes_tensor,
    get_parameter,
    get_server_state,
    remove_server_state,
    tensor_from_input,
    triton_dtype_to_numpy,
)


_PENDING_REQUEST_POLL_SECONDS = 0.1
SharedMemoryPrincipalResolver = Callable[[Any], str]


def _wait_for_pending_request(
    pending: Any, context: Any, timeout_seconds: Optional[float] = None
) -> Optional[grpc.StatusCode]:
    """Wait for completion while observing gRPC cancellation and deadlines.

    Args:
        pending: Pending request whose completion event is observed.
        context: gRPC server context associated with the client RPC.
        timeout_seconds: Server-side maximum time to await a sink response.

    Returns:
        `None` when the request completed, otherwise the status that should end
        the RPC.
    """
    deadline = (
        None if timeout_seconds is None else time.monotonic() + timeout_seconds
    )
    while True:
        remaining = context.time_remaining()
        if remaining is not None and remaining <= 0:
            return grpc.StatusCode.DEADLINE_EXCEEDED
        if not context.is_active():
            return grpc.StatusCode.CANCELLED
        if deadline is not None:
            server_remaining = deadline - time.monotonic()
            if server_remaining <= 0:
                return grpc.StatusCode.DEADLINE_EXCEEDED
            remaining = (
                server_remaining
                if remaining is None
                else min(remaining, server_remaining)
            )
        timeout = _PENDING_REQUEST_POLL_SECONDS
        if remaining is not None:
            timeout = min(timeout, remaining)
        if pending.done.wait(timeout):
            return None


# Largest gRPC message that the server receives or sends by default: room for several
# Full-HD frames in one request. gRPC's own default of 4 MiB refuses a single
# 1920 x 1080 RGB frame.
DEFAULT_MAX_MESSAGE_BYTES = 64 * 2**20


class TritonCompatGrpcServer:
    """Run a Triton-compatible gRPC server backed by a named runtime state."""

    def __init__(
        self,
        state_name: str,
        bind_address: str = "127.0.0.1:8001",
        model_name: Optional[str] = None,
        model_version: str = "",
        model_platform: str = "python",
        model_inputs: Optional[Sequence[Dict[str, Any]]] = None,
        model_outputs: Optional[Sequence[Dict[str, Any]]] = None,
        max_workers: int = 8,
        request_timeout_seconds: Optional[float] = 60.0,
        server_credentials: Optional[Any] = None,
        allow_insecure_non_loopback: bool = False,
        shared_memory_principal_resolver: Optional[SharedMemoryPrincipalResolver] = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ):
        """Create and immediately start a server for a shared runtime state.

        Args:
            state_name: Process-local runtime-state key shared with the request sink.
            bind_address: Address on which to expose Triton's gRPC API.
            model_name: Model accepted by inference requests; ``None`` accepts the
                request's model name.
            model_version: Optional version used to validate requests and advertise
                metadata.
            model_platform: Triton platform string returned by ``ModelMetadata``.
            model_inputs: Input signature advertised to Triton clients.
            model_outputs: Output signature advertised to Triton clients and sinks.
            max_workers: Maximum gRPC request-handler threads.
            request_timeout_seconds: Maximum time to await a sink response. Set
                to ``None`` only when an external deadline is guaranteed.
            server_credentials: gRPC TLS credentials used for a non-loopback
                listener. When omitted, the server accepts only insecure gRPC.
            allow_insecure_non_loopback: Permit insecure gRPC on a non-loopback
                listener. Keep this disabled outside trusted networks.
            shared_memory_principal_resolver: Maps a gRPC context to the
                authenticated owner of shared-memory regions.
            max_message_bytes: Largest gRPC message, in bytes, that the server
                receives or sends. Data sent in shared memory does not count.

        The constructor normalizes and stores model metadata before registering the
        servicer, then starts listening. Call :meth:`stop` to release the server.
        """
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        if request_timeout_seconds is not None and request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive or None")
        if max_message_bytes <= 0:
            raise ValueError("max_message_bytes must be positive")

        self.state = get_server_state(state_name)
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=max_workers),
            options=[
                ("grpc.max_receive_message_length", max_message_bytes),
                ("grpc.max_send_message_length", max_message_bytes),
            ],
        )
        self._shutdown_lock = threading.Lock()
        self._shutdown_complete: Optional[threading.Event] = None
        self._bind_address = bind_address
        self._state_name = state_name
        self._model_name = model_name
        self._model_version = model_version
        self._model_platform = model_platform
        self._model_inputs = _normalize_tensor_metadata(model_inputs, "model_inputs")
        self._model_outputs = _normalize_tensor_metadata(model_outputs, "model_outputs")
        self._request_timeout_seconds = request_timeout_seconds
        self.state.set_model_metadata(self._model_inputs, self._model_outputs)

        if (
            server_credentials is None
            and not allow_insecure_non_loopback
            and not _is_loopback_bind_address(bind_address)
        ):
            raise ValueError(
                "TLS credentials are required for a non-loopback bind address"
            )

        # This generated helper binds the Python methods below to the Triton
        # ``GRPCInferenceService`` methods declared in the installed protobuf API.
        from tritonclient.grpc import service_pb2_grpc

        service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(
            _TritonInferenceServicer(
                state_name,
                model_name,
                model_version,
                model_platform,
                self._model_inputs,
                self._model_outputs,
                request_timeout_seconds,
                shared_memory_principal_resolver,
            ),
            self._server,
        )
        if server_credentials is None:
            port = self._server.add_insecure_port(bind_address)
        else:
            port = self._server.add_secure_port(bind_address, server_credentials)
        if port == 0:
            raise RuntimeError(
                f"Unable to bind Triton gRPC server to {bind_address}"
            )
        self.port = port
        self._server.start()

    def stop(self, grace: Optional[float] = None):
        """Stop the server and release its runtime resources.

        Args:
            grace: Maximum seconds to wait before cancelling active RPCs.

        Returns:
            Event that signals when the server has stopped and cleanup completed.
        """
        with self._shutdown_lock:
            if self._shutdown_complete is not None:
                return self._shutdown_complete
            stopped = self._server.stop(grace)
            self._shutdown_complete = threading.Event()
            threading.Thread(
                target=self._close_after_stop,
                args=(stopped,),
                daemon=True,
            ).start()
            return self._shutdown_complete

    def _close_after_stop(self, stopped: threading.Event) -> None:
        """Release runtime resources after gRPC has ended all active calls."""
        try:
            stopped.wait()
            try:
                self.state.close()
            finally:
                remove_server_state(self._state_name, self.state)
        finally:
            self._shutdown_complete.set()


class _TritonInferenceServicer:
    """Translate schema-generated Triton gRPC calls to one runtime state.

    ``request`` and returned values are generated protobuf messages from
    ``tritonclient.grpc.service_pb2``. ``context`` is the gRPC server context;
    validation and sink errors are reported with ``context.abort`` so clients
    receive a normal gRPC status instead of a Python exception.
    """

    def __init__(
        self,
        state_name: str,
        model_name: Optional[str],
        model_version: str,
        model_platform: str,
        model_inputs: Sequence[Dict[str, Any]],
        model_outputs: Sequence[Dict[str, Any]],
        request_timeout_seconds: Optional[float] = 60.0,
        shared_memory_principal_resolver: Optional[SharedMemoryPrincipalResolver] = None,
    ):
        """Bind a gRPC servicer to the named state and a fixed model signature.

        Args:
            state_name: Name of the runtime state that queues and resolves requests.
            model_name: Optional model-name restriction for ``ModelInfer`` calls.
            model_version: Version restriction used by model and readiness RPCs.
            model_platform: Platform returned in model metadata.
            model_inputs: Normalized input metadata to expose to clients.
            model_outputs: Normalized output metadata to expose to clients.
            request_timeout_seconds: Maximum time to await a sink response.
            shared_memory_principal_resolver: Maps a gRPC context to the owner
                of a shared-memory region, when shared-memory RPCs are enabled.

        The server creates one servicer per gRPC server. It retains metadata copies
        so responses stay stable even if callers later modify their input lists.
        """
        self.state = get_server_state(state_name)
        self.model_name = model_name
        self.model_version = model_version
        self.model_platform = model_platform
        self.model_inputs = list(model_inputs)
        self.model_outputs = list(model_outputs)
        self.request_timeout_seconds = request_timeout_seconds
        self.shared_memory_principal_resolver = shared_memory_principal_resolver

    def ModelInfer(self, request, context):
        """Handle Triton's unary ``ModelInfer`` RPC.

        Inputs are decoded from the protobuf message into runtime values, then the
        handler waits until a sink resolves the pending request or the RPC is
        cancelled or expires. The returned ``ModelInferResponse`` carries output
        descriptors plus either inline raw bytes or writes to the shared-memory
        region selected by the client.

        Args:
            request: Generated `ModelInferRequest` protobuf message.
            context: gRPC context used to report validation and sink failures.

        Returns:
            Generated `ModelInferResponse` containing the prepared outputs.
        """
        try:
            principal = (
                self._shared_memory_principal(context)
                if self._request_uses_shared_memory(request)
                else None
            )
            parsed = self._parse_model_infer_request(request, principal)
        except Exception as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        if not self.state.sink_ready:
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "Inference sink is not ready",
            )
        # The source owns the RPC while a sink may process it in another process.
        try:
            pending = self.state.enqueue(parsed)
        except RuntimeError as exc:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        removed = False
        try:
            status = _wait_for_pending_request(
                pending, context, self.request_timeout_seconds
            )
            if status is not None:
                context.abort(
                    status, "Inference request ended before the sink replied"
                )
            try:
                pending = self.state.pop_pending(pending.source_id)
            except KeyError:
                # state.close() removed the request while it waited.
                context.abort(
                    grpc.StatusCode.UNAVAILABLE,
                    "The server stopped before the request was answered",
                )
            removed = True
            if pending.error is not None:
                context.abort(grpc.StatusCode.INTERNAL, str(pending.error))
            try:
                return _build_model_infer_response(
                    pending.response, self.state, pending.request.shared_memory_principal
                )
            except (ValueError, RuntimeError) as exc:
                context.abort(grpc.StatusCode.INTERNAL, f"Invalid sink response: {exc}")
        finally:
            if not removed:
                try:
                    self.state.cancel_pending(pending.source_id)
                except KeyError:
                    pass

    def SystemSharedMemoryRegister(self, request, context):
        """Register a POSIX shared-memory region for tensor transfers.

        Args:
            request: Generated system-memory registration request.
            context: gRPC context used to report invalid registrations.

        Returns:
            Empty generated registration response.
        """
        principal = self._shared_memory_principal(context)
        try:
            self.state.register_region(
                principal, request.name, request.key, request.offset, request.byte_size
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        from tritonclient.grpc import service_pb2

        return service_pb2.SystemSharedMemoryRegisterResponse()

    def SystemSharedMemoryUnregister(self, request, context):
        """Unregister one system region, or every region when no name is supplied.

        Args:
            request: Generated system-memory unregistration request.
            context: Unused gRPC context.

        Returns:
            Empty generated unregistration response.
        """
        principal = self._shared_memory_principal(context)
        self.state.unregister_region(principal, request.name or None)
        from tritonclient.grpc import service_pb2

        return service_pb2.SystemSharedMemoryUnregisterResponse()

    def SystemSharedMemoryStatus(self, request, context):
        """Return metadata for registered system shared-memory regions.

        Args:
            request: Generated system-memory status request.
            context: Unused gRPC context.

        Returns:
            Generated response describing one requested region or every region.
        """
        principal = self._shared_memory_principal(context)
        from tritonclient.grpc import service_pb2

        response = service_pb2.SystemSharedMemoryStatusResponse()
        for name, region in self.state.system_shared_memory_status(
            principal, request.name or None
        ).items():
            status = response.regions[name]
            status.name = region.name
            status.key = region.key
            status.offset = region.offset
            status.byte_size = region.byte_size
        return response

    def CudaSharedMemoryRegister(self, request, context):
        """Register a CUDA IPC region for tensor transfers.

        Args:
            request: Generated CUDA-memory registration request.
            context: gRPC context used to report invalid registrations.

        Returns:
            Empty generated registration response.
        """
        principal = self._shared_memory_principal(context)
        try:
            self.state.register_cuda_region(
                principal,
                request.name,
                request.raw_handle,
                request.device_id,
                request.byte_size,
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        from tritonclient.grpc import service_pb2

        return service_pb2.CudaSharedMemoryRegisterResponse()

    def CudaSharedMemoryUnregister(self, request, context):
        """Unregister one CUDA region, or every region when no name is supplied.

        Args:
            request: Generated CUDA-memory unregistration request.
            context: Unused gRPC context.

        Returns:
            Empty generated unregistration response.
        """
        principal = self._shared_memory_principal(context)
        self.state.unregister_cuda_region(principal, request.name or None)
        from tritonclient.grpc import service_pb2

        return service_pb2.CudaSharedMemoryUnregisterResponse()

    def CudaSharedMemoryStatus(self, request, context):
        """Return metadata for registered CUDA shared-memory regions.

        Args:
            request: Generated CUDA-memory status request.
            context: Unused gRPC context.

        Returns:
            Generated response describing one requested region or every region.
        """
        principal = self._shared_memory_principal(context)
        from tritonclient.grpc import service_pb2

        response = service_pb2.CudaSharedMemoryStatusResponse()
        for name, region in self.state.cuda_status(principal, request.name or None).items():
            status = response.regions[name]
            status.name = region.name
            status.device_id = region.device_id
            status.byte_size = region.byte_size
        return response

    def ServerLive(self, request, context):
        """Report that this compatibility server process is live.

        Args:
            request: Generated liveness request.
            context: Unused gRPC context.

        Returns:
            Generated response with `live` set to `True`.
        """
        from tritonclient.grpc import service_pb2

        return service_pb2.ServerLiveResponse(live=True)

    def ServerReady(self, request, context):
        """Report that this compatibility server is ready to accept requests.

        Args:
            request: Generated readiness request.
            context: Unused gRPC context.

        Returns:
            Generated response with `ready` set to `True`.
        """
        from tritonclient.grpc import service_pb2

        return service_pb2.ServerReadyResponse(ready=self.state.sink_ready)

    def ServerMetadata(self, request, context):
        """Return static compatibility-server metadata.

        Args:
            request: Generated server-metadata request.
            context: Unused gRPC context.

        Returns:
            Generated response with the compatibility-server name and version.
        """
        from tritonclient.grpc import service_pb2

        return service_pb2.ServerMetadataResponse(
            name="deepbriq-triton-compat-server",
            version=__version__,
        )

    def ModelReady(self, request, context):
        """Report readiness for the configured model and compatible version.

        Args:
            request: Generated model-readiness request.
            context: Unused gRPC context.

        Returns:
            Generated response indicating whether the requested model is served.
        """
        from tritonclient.grpc import service_pb2

        model_name = self.model_name or request.name
        ready = self.state.sink_ready and request.name == model_name and (
            request.version in ("", self.model_version)
            or self.model_version in ("", request.version)
        )
        return service_pb2.ModelReadyResponse(ready=ready)

    def ModelMetadata(self, request, context):
        """Return the static model signature advertised by this server.

        Args:
            request: Generated model-metadata request.
            context: Unused gRPC context.

        Returns:
            Generated response containing the configured input and output metadata.
        """
        from tritonclient.grpc import service_pb2

        response = service_pb2.ModelMetadataResponse(
            name=self.model_name or request.name,
            platform=self.model_platform,
        )
        if self.model_version:
            response.versions.append(str(self.model_version))
        elif request.version:
            response.versions.append(str(request.version))
        for tensor_meta in self.model_inputs:
            metadata = response.inputs.add()
            metadata.name = tensor_meta["name"]
            metadata.datatype = tensor_meta["datatype"]
            metadata.shape.extend(tensor_meta["shape"])
        for tensor_meta in self.model_outputs:
            metadata = response.outputs.add()
            metadata.name = tensor_meta["name"]
            metadata.datatype = tensor_meta["datatype"]
            metadata.shape.extend(tensor_meta["shape"])
        return response

    def ModelStreamInfer(self, request_iterator, context):
        """Reject streaming inference because only unary inference is supported.

        Args:
            request_iterator: Stream of generated inference requests.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Streaming inference is not supported")

    def ModelConfig(self, request, context):
        """Reject model-configuration requests.

        Args:
            request: Generated model-configuration request.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Model config is not supported")

    def ModelStatistics(self, request, context):
        """Reject model-statistics requests.

        Args:
            request: Generated model-statistics request.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Model statistics are not supported")

    def RepositoryIndex(self, request, context):
        """Reject repository-index requests.

        Args:
            request: Generated repository-index request.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Repository index is not supported")

    def RepositoryModelLoad(self, request, context):
        """Reject repository-model load requests.

        Args:
            request: Generated model-load request.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Repository model load is not supported")

    def RepositoryModelUnload(self, request, context):
        """Reject repository-model unload requests.

        Args:
            request: Generated model-unload request.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Repository model unload is not supported")

    def TraceSetting(self, request, context):
        """Reject trace-setting requests.

        Args:
            request: Generated trace-setting request.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Trace settings are not supported")

    def LogSettings(self, request, context):
        """Reject log-setting requests.

        Args:
            request: Generated log-setting request.
            context: gRPC context used to return `UNIMPLEMENTED`.
        """
        self._abort_unimplemented(context, "Log settings are not supported")

    def _parse_model_infer_request(
        self, request, shared_memory_principal: Optional[str] = None
    ) -> ParsedInferRequest:
        """Convert generated ``ModelInferRequest`` data to a runtime request.

        ``raw_input_contents`` holds one entry for each input that is not read
        from shared memory, in the order of ``request.inputs``; an input whose
        ``parameters`` name a shared-memory region has no entry. This is how
        ``tritonclient`` packs a request, so ``raw_index`` counts only the inputs
        without a region.
        """
        if self.model_name is not None and request.model_name != self.model_name:
            raise ValueError(
                f"Unexpected model_name {request.model_name!r}, expected {self.model_name!r}"
            )
        if (
            self.model_version not in ("", request.model_version)
            and request.model_version != ""
        ):
            raise ValueError(
                "Unexpected model_version "
                f"{request.model_version!r}, expected {self.model_version!r}"
            )

        # Triton permits raw tensor bytes, protobuf ``contents``, or shared memory.
        raw_input_contents = list(getattr(request, "raw_input_contents", []))
        input_signatures = {item["name"]: item for item in self.model_inputs}
        seen_inputs = set()
        parsed_inputs: Dict[str, object] = {}
        input_datatypes: Dict[str, str] = {}
        raw_index = 0
        for infer_input in request.inputs:
            if infer_input.name in seen_inputs:
                raise ValueError(f"Duplicate input tensor: {infer_input.name}")
            seen_inputs.add(infer_input.name)
            signature = input_signatures.get(infer_input.name)
            if self.model_inputs and signature is None:
                raise ValueError(f"Unexpected input tensor: {infer_input.name}")
            if signature is not None:
                _validate_tensor_signature(infer_input, signature, "input")
            parsed_inputs[infer_input.name] = tensor_from_input(
                infer_input,
                raw_input_contents,
                raw_index,
                self.state.regions(shared_memory_principal)
                if shared_memory_principal is not None
                else {},
            )
            if get_parameter(infer_input.parameters, "shared_memory_region") is None:
                raw_index += 1
            input_datatypes[infer_input.name] = infer_input.datatype

        if not parsed_inputs:
            raise ValueError(
                "ModelInfer request must include at least one input tensor"
            )
        if self.model_inputs and seen_inputs != set(input_signatures):
            missing = sorted(set(input_signatures) - seen_inputs)
            raise ValueError(f"Missing required input tensors: {', '.join(missing)}")

        # Output entries do not contain data. They select outputs and can direct
        # their serialized bytes to a registered shared-memory region.
        requested_outputs: List[RequestedOutput] = []
        output_signatures = {item["name"]: item for item in self.model_outputs}
        seen_outputs = set()
        for output in request.outputs:
            if output.name in seen_outputs:
                raise ValueError(f"Duplicate requested output: {output.name}")
            seen_outputs.add(output.name)
            if self.model_outputs and output.name not in output_signatures:
                raise ValueError(f"Unexpected requested output: {output.name}")
            requested_outputs.append(
                RequestedOutput(
                    name=output.name,
                    shared_memory_region=get_parameter(
                        output.parameters, "shared_memory_region"
                    ),
                    shared_memory_offset=int(
                        get_parameter(output.parameters, "shared_memory_offset", 0)
                    ),
                    shared_memory_byte_size=get_parameter(
                        output.parameters, "shared_memory_byte_size"
                    ),
                )
            )

        request_parameters = {
            key: get_parameter(request.parameters, key)
            for key in getattr(request, "parameters", {})
        }
        return ParsedInferRequest(
            request_id=request.id or "",
            grpc_request_id=request.id or "",
            model_name=request.model_name,
            model_version=request.model_version or "-1",
            inputs=parsed_inputs,
            input_datatypes=input_datatypes,
            requested_outputs=requested_outputs,
            parameters=request_parameters,
            shared_memory_principal=shared_memory_principal,
        )

    @staticmethod
    def _request_uses_shared_memory(request) -> bool:
        """Return whether a request selects a shared-memory input or output."""
        tensors = list(getattr(request, "inputs", [])) + list(
            getattr(request, "outputs", [])
        )
        return any(
            get_parameter(tensor.parameters, "shared_memory_region") is not None
            for tensor in tensors
        )

    @staticmethod
    def _abort_unimplemented(context, message: str):
        context.abort(grpc.StatusCode.UNIMPLEMENTED, message)

    def _shared_memory_principal(self, context) -> str:
        """Return the authenticated principal for a shared-memory operation."""
        if self.shared_memory_principal_resolver is None:
            context.abort(
                grpc.StatusCode.PERMISSION_DENIED,
                "Shared memory requires an authenticated principal",
            )
        try:
            principal = self.shared_memory_principal_resolver(context)
        except Exception:
            context.abort(
                grpc.StatusCode.UNAUTHENTICATED,
                "Unable to authenticate shared-memory client",
            )
        if not isinstance(principal, str) or not principal:
            context.abort(
                grpc.StatusCode.UNAUTHENTICATED,
                "Unable to authenticate shared-memory client",
            )
        return principal


def _build_model_infer_response(response, state, shared_memory_principal=None):
    """Build the schema-generated ``ModelInferResponse`` for a sink response.

    Triton's response describes every output in ``outputs``. Tensor bytes are
    appended in matching order to ``raw_output_contents`` only for inline
    delivery; for shared-memory delivery, the descriptor is still present but the
    bytes are written to the client's registered region instead.
    """
    from tritonclient.grpc import service_pb2

    grpc_response = service_pb2.ModelInferResponse()
    grpc_response.model_name = response.model_name
    grpc_response.model_version = response.model_version
    grpc_response.id = response.request_id

    output_signatures = {item["name"]: item for item in state.model_outputs}
    requested_names = set(response.requested_outputs)
    seen_outputs = set()
    for output in response.outputs:
        if output.name in seen_outputs:
            raise ValueError(f"Duplicate response output: {output.name}")
        seen_outputs.add(output.name)
        signature = output_signatures.get(output.name)
        if state.model_outputs and signature is None:
            raise ValueError(f"Unexpected response output: {output.name}")
        if signature is not None:
            _validate_output_signature(output, signature)
        if requested_names and output.name not in requested_names:
            raise ValueError(f"Response output was not requested: {output.name}")
        grpc_output = grpc_response.outputs.add()
        grpc_output.name = output.name
        grpc_output.datatype = output.datatype
        grpc_output.shape.extend(list(output.array.shape))
        serialized = _serialize_output_tensor(output.array, output.datatype)
        requested = response.requested_outputs.get(output.name)
        # Triton returns inline bytes unless the client explicitly requested a
        # registered system or CUDA region for this output.
        if requested is None or requested.shared_memory_region is None:
            grpc_response.raw_output_contents.append(serialized)
            continue

        # Keep raw-output entries aligned with ``outputs`` even when the bytes
        # were written to a client shared-memory region.
        grpc_response.raw_output_contents.append(b"")

        regions = (
            state.regions(shared_memory_principal)
            if shared_memory_principal is not None
            else {}
        )
        region = regions.get(requested.shared_memory_region)
        if region is None:
            raise ValueError(
                f"Unknown shared memory region {requested.shared_memory_region} "
                f"for output {output.name}"
            )
        if (
            requested.shared_memory_byte_size is not None
            and len(serialized) > requested.shared_memory_byte_size
        ):
            raise ValueError(
                f"Output {output.name} does not fit in shared memory region "
                f"{requested.shared_memory_region}"
            )
        region.write(requested.shared_memory_offset, serialized)

    return grpc_response


def _is_loopback_bind_address(bind_address: str) -> bool:
    """Return whether a gRPC bind address has a loopback host."""
    host = bind_address.rsplit(":", 1)[0].strip("[]")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_tensor_signature(tensor, signature: Dict[str, Any], kind: str) -> None:
    """Validate an input tensor against declared model metadata."""
    if tensor.datatype != signature["datatype"]:
        raise ValueError(f"Unexpected {kind} datatype for {tensor.name}")
    actual_shape = list(tensor.shape)
    expected_shape = signature["shape"]
    if len(actual_shape) != len(expected_shape) or any(
        expected >= 0 and actual != expected
        for actual, expected in zip(actual_shape, expected_shape)
    ):
        raise ValueError(f"Unexpected {kind} shape for {tensor.name}")


def _validate_output_signature(output, signature: Dict[str, Any]) -> None:
    """Validate a sink-produced output against declared model metadata."""
    if output.datatype != signature["datatype"]:
        raise ValueError(f"Unexpected response output datatype for {output.name}")
    actual_shape = list(output.array.shape)
    expected_shape = signature["shape"]
    if len(actual_shape) != len(expected_shape) or any(
        expected >= 0 and actual != expected
        for actual, expected in zip(actual_shape, expected_shape)
    ):
        raise ValueError(f"Unexpected response output shape for {output.name}")


def _normalize_tensor_metadata(
    tensor_metadata: Optional[Sequence[Dict[str, Any]]], field_name: str
) -> List[Dict[str, Any]]:
    """Validate and copy model input/output metadata into the API's common shape."""
    if tensor_metadata is None:
        return []

    normalized_metadata: List[Dict[str, Any]] = []
    for index, tensor_meta in enumerate(tensor_metadata):
        if not isinstance(tensor_meta, dict):
            raise TypeError(
                f"{field_name}[{index}] must be a dict with name, datatype, and shape entries"
            )
        try:
            name = tensor_meta["name"]
            datatype = tensor_meta["datatype"]
            shape = tensor_meta["shape"]
        except KeyError as exc:
            raise ValueError(
                f"{field_name}[{index}] must define name, datatype, and shape"
            ) from exc
        if not isinstance(name, str) or name == "":
            raise ValueError(f"{field_name}[{index}].name must be a non-empty string")
        if not isinstance(datatype, str) or datatype == "":
            raise ValueError(
                f"{field_name}[{index}].datatype must be a non-empty string"
            )
        if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes)):
            raise ValueError(
                f"{field_name}[{index}].shape must be a sequence of integers"
            )
        normalized = {
            "name": name,
            "datatype": datatype,
            "shape": [int(dim) for dim in shape],
        }
        if "tensor_order" in tensor_meta:
            order = tensor_meta["tensor_order"]
            if (
                not isinstance(order, Sequence)
                or isinstance(order, (str, bytes))
                or len(order) != len(shape)
                or any(not isinstance(axis, str) or not axis.strip() for axis in order)
                or len(set(order)) != len(order)
            ):
                raise ValueError(
                    f"{field_name}[{index}] ({name}).tensor_order must name "
                    "each shape axis with a unique non-empty string"
                )
            normalized["tensor_order"] = list(order)
        normalized_metadata.append(normalized)
    return normalized_metadata


def load_model_metadata_from_repository(
    model_repository_path: str, model_name: str
) -> tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read model metadata from a Triton `config.pbtxt` file.

    ``model_config_pb2.ModelConfig`` comes from the same installed Triton client
    package as the service protocol. Parsing the text-format config keeps
    advertised model metadata aligned with a conventional Triton repository.

    Args:
        model_repository_path: Root directory containing the model repository.
        model_name: Directory name of the model to load.

    Returns:
        Model name, platform, input metadata, and output metadata.

    Raises:
        FileNotFoundError: If the model configuration file does not exist.
        text_format.ParseError: If the configuration is not valid protobuf text.
    """
    from tritonclient.grpc import model_config_pb2

    config_path = Path(model_repository_path) / model_name / "config.pbtxt"
    if not config_path.exists():
        raise FileNotFoundError(f"Triton model config not found: {config_path}")

    config = model_config_pb2.ModelConfig()
    with config_path.open("r", encoding="utf-8") as file:
        text_format.Parse(file.read(), config)

    return (
        config.name or model_name,
        config.platform or "python",
        [_tensor_metadata_to_dict(tensor) for tensor in config.input],
        [_tensor_metadata_to_dict(tensor) for tensor in config.output],
    )


def _tensor_metadata_to_dict(tensor: Any) -> Dict[str, Any]:
    from tritonclient.grpc import model_config_pb2

    return {
        "name": tensor.name,
        "datatype": model_config_pb2.DataType.Name(tensor.data_type).removeprefix(
            "TYPE_"
        ),
        "shape": list(tensor.dims),
    }


def _serialize_output_tensor(array, datatype: str) -> bytes:
    """Encode a NumPy-compatible output in Triton's raw-output wire format."""
    import numpy as np

    output = np.asarray(array)
    if datatype == "BYTES":
        return encode_triton_bytes_tensor(output)
    return output.astype(triton_dtype_to_numpy(datatype), copy=False).tobytes(order="C")
