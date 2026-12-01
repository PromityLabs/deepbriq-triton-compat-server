"""Expose the public API for the Triton compatibility server package.

The package translates Triton gRPC inference requests into pending work for
application-specific sinks and provides helpers for tensor and shared-memory
transport.

The names listed in ``__all__`` are the public API. Other names in the modules
of the package can change without notice.
"""

__version__ = "0.1.0"

from .grpc_server import TritonCompatGrpcServer, load_model_metadata_from_repository
from .request_service import (
    RequestServiceCredentials,
    get_discovered_request_service_credentials,
    get_process_request_context,
    reject_process_request,
    resolve_process_request,
)
from .runtime import (
    ParsedInferRequest,
    PendingRequestContext,
    PreparedInferResponse,
    PreparedOutputTensor,
    RequestedOutput,
    SharedMemoryTensor,
    TritonServerState,
    build_empty_outputs,
    get_server_state,
    numpy_dtype_to_triton,
)

__all__ = [
    "__version__",
    "ParsedInferRequest",
    "PendingRequestContext",
    "PreparedInferResponse",
    "PreparedOutputTensor",
    "RequestServiceCredentials",
    "RequestedOutput",
    "SharedMemoryTensor",
    "TritonCompatGrpcServer",
    "TritonServerState",
    "build_empty_outputs",
    "get_discovered_request_service_credentials",
    "get_process_request_context",
    "get_server_state",
    "load_model_metadata_from_repository",
    "numpy_dtype_to_triton",
    "reject_process_request",
    "resolve_process_request",
]
