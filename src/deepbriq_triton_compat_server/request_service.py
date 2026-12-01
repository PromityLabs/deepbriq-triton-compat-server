"""Authenticated, non-pickle IPC for cross-process Triton request handling."""

import base64
import hashlib
import json
import os
import secrets
import tempfile
import threading
from dataclasses import dataclass
from multiprocessing.connection import AuthenticationError, Client, Listener
from typing import Any, Dict, Optional, Protocol

import numpy as np


_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class TritonRequestServiceState(Protocol):
    """Define pending-request operations exposed by a source process."""

    def get_pending_context(self, source_id: int) -> Any:
        """Return the context associated with a pending request."""

    def resolve(self, source_id: int, response: Any) -> bool:
        """Resolve a pending request; ``False`` when it is no longer pending."""

    def reject(self, source_id: int, error: BaseException) -> bool:
        """Reject a pending request; ``False`` when it is no longer pending."""


@dataclass(frozen=True)
class RequestServiceCredentials:
    """Opaque capability required to access one request service.

    Pass this only to trusted sink processes, for example through a process
    creation argument. It deliberately cannot be derived from the source name.
    """

    address: str
    authkey: bytes


def _credential_discovery_address(name: str) -> str:
    """Return the stable local socket used to discover one source's credentials."""
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return os.path.join(tempfile.gettempdir(), f"triton-compat-{digest}.sock")


def _request_service_address() -> str:
    """Allocate an unpredictable path for a new Unix-domain socket."""
    directory = tempfile.mkdtemp(prefix="triton-compat-")
    os.chmod(directory, 0o700)
    return os.path.join(directory, "request.sock")


def _encode_json(value: Any) -> Any:
    """Convert protocol values to a JSON-safe representation."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"type": "bytes", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return {
                "type": "object_array",
                "shape": list(value.shape),
                "values": _encode_json(value.tolist()),
            }
        return {
            "type": "array",
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "data": base64.b64encode(value.tobytes()).decode("ascii"),
        }
    if isinstance(value, (list, tuple)):
        return [_encode_json(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {
            "type": "dict",
            "items": {key: _encode_json(item) for key, item in value.items()},
        }
    raise TypeError(f"Unsupported request-service value: {type(value).__name__}")


def _decode_json(value: Any) -> Any:
    """Restore values accepted by :func:`_encode_json`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_decode_json(item) for item in value]
    if not isinstance(value, dict):
        raise ValueError("Request-service payload contains an invalid value")
    value_type = value.get("type")
    if value_type == "bytes":
        return base64.b64decode(value["data"], validate=True)
    if value_type == "array":
        dtype = np.dtype(value["dtype"])
        shape = tuple(value["shape"])
        data = base64.b64decode(value["data"], validate=True)
        array = np.frombuffer(data, dtype=dtype)
        return array.reshape(shape).copy()
    if value_type == "object_array":
        array = np.asarray(_decode_json(value["values"]), dtype=np.object_)
        return array.reshape(tuple(value["shape"]))
    if value_type == "dict":
        items = value["items"]
        if not isinstance(items, dict):
            raise ValueError("Request-service dictionary contains invalid items")
        return {key: _decode_json(item) for key, item in items.items()}
    if value_type is not None:
        raise ValueError("Request-service payload contains an unknown value type")
    raise ValueError("Request-service payload contains an untagged object")


def _encode_requested_output(output: Any) -> Dict[str, Any]:
    return {
        "name": output.name,
        "shared_memory_region": output.shared_memory_region,
        "shared_memory_offset": output.shared_memory_offset,
        "shared_memory_byte_size": output.shared_memory_byte_size,
    }


def _decode_requested_output(value: Dict[str, Any]) -> Any:
    from .runtime import RequestedOutput

    return RequestedOutput(**value)


def _encode_context(context: Any) -> Dict[str, Any]:
    return {
        "requested_outputs": [
            _encode_requested_output(output) for output in context.requested_outputs
        ],
        "model_name": context.model_name,
        "model_version": context.model_version,
        "grpc_request_id": context.grpc_request_id,
        "model_outputs": _encode_json(context.model_outputs),
    }


def _decode_context(value: Dict[str, Any]) -> Any:
    from .runtime import PendingRequestContext

    return PendingRequestContext(
        requested_outputs=[
            _decode_requested_output(output) for output in value["requested_outputs"]
        ],
        model_name=value["model_name"],
        model_version=value["model_version"],
        grpc_request_id=value["grpc_request_id"],
        model_outputs=_decode_json(value["model_outputs"]),
    )


def _encode_response(response: Any) -> Dict[str, Any]:
    return {
        "model_name": response.model_name,
        "model_version": response.model_version,
        "request_id": response.request_id,
        "outputs": [
            {
                "name": output.name,
                "array": _encode_json(output.array),
                "datatype": output.datatype,
                "shared_memory_region": output.shared_memory_region,
                "shared_memory_offset": output.shared_memory_offset,
                "shared_memory_byte_size": output.shared_memory_byte_size,
            }
            for output in response.outputs
        ],
        "parameters": _encode_json(response.parameters),
        "requested_outputs": {
            name: _encode_requested_output(output)
            for name, output in response.requested_outputs.items()
        },
    }


def _decode_response(value: Dict[str, Any]) -> Any:
    from .runtime import PreparedInferResponse, PreparedOutputTensor

    return PreparedInferResponse(
        model_name=value["model_name"],
        model_version=value["model_version"],
        request_id=value["request_id"],
        outputs=[
            PreparedOutputTensor(
                name=output["name"],
                array=_decode_json(output["array"]),
                datatype=output["datatype"],
                shared_memory_region=output["shared_memory_region"],
                shared_memory_offset=output["shared_memory_offset"],
                shared_memory_byte_size=output["shared_memory_byte_size"],
            )
            for output in value["outputs"]
        ],
        parameters=_decode_json(value["parameters"]),
        requested_outputs={
            name: _decode_requested_output(output)
            for name, output in value["requested_outputs"].items()
        },
    )


def _send(connection: Any, message: Dict[str, Any]) -> None:
    """Send a JSON protocol message without invoking pickle serialization."""
    payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError("Request-service message exceeds the maximum size")
    connection.send_bytes(payload)


def _receive(connection: Any) -> Dict[str, Any]:
    """Read and validate one JSON protocol message without unpickling it."""
    payload = connection.recv_bytes(_MAX_MESSAGE_BYTES)
    message = json.loads(payload.decode("utf-8"))
    if not isinstance(message, dict):
        raise ValueError("Request-service message must be an object")
    return message


class TritonRequestService:
    """Expose one source process's pending requests over an authenticated socket."""

    def __init__(self, name: str, state: TritonRequestServiceState) -> None:
        """Start a background service and create credentials for trusted sinks.

        Args:
            name: Source identifier used only to label the service thread.
            state: Backend that retrieves or resolves pending requests.
        """
        self._state = state
        self._address = _request_service_address()
        self._credentials = RequestServiceCredentials(
            self._address, secrets.token_bytes(32)
        )
        self._listener = Listener(
            self._address, family="AF_UNIX", authkey=self._credentials.authkey
        )
        os.chmod(self._address, 0o600)
        self._thread = threading.Thread(
            target=self._serve, name=f"triton-request-service-{name}", daemon=True
        )
        self._thread.start()

    @property
    def credentials(self) -> RequestServiceCredentials:
        """Return the opaque capability required by a trusted sink."""
        return self._credentials

    def close(self) -> None:
        """Stop accepting requests and remove this service's socket files."""
        self._listener.close()
        try:
            os.unlink(self._address)
        except FileNotFoundError:
            pass
        try:
            os.rmdir(os.path.dirname(self._address))
        except FileNotFoundError:
            pass
        except OSError:
            # A client can still be finishing its final request. The socket has
            # already been removed; leave the private directory for the OS.
            pass

    def _serve(self) -> None:
        while True:
            try:
                connection = self._listener.accept()
            except AuthenticationError:
                continue
            except (OSError, EOFError):
                return
            threading.Thread(
                target=self._handle_connection, args=(connection,), daemon=True
            ).start()

    def _handle_connection(self, connection: Any) -> None:
        try:
            message = _receive(connection)
            operation = message["operation"]
            source_id = message["source_id"]
            if not isinstance(source_id, int):
                raise ValueError("Request-service source_id must be an integer")
            if operation == "context":
                result = {
                    "context": _encode_context(
                        self._state.get_pending_context(source_id)
                    )
                }
            elif operation == "resolve":
                resolved = self._state.resolve(source_id, _decode_response(message["response"]))
                result = {"resolved": resolved}
            elif operation == "reject":
                error = message["error"]
                if not isinstance(error, str):
                    raise ValueError("Request-service error must be a string")
                result = {"rejected": self._state.reject(source_id, RuntimeError(error))}
            else:
                raise ValueError(
                    f"Unsupported Triton request-service operation: {operation}"
                )
            _send(connection, {"success": True, "result": result})
        except BaseException as exc:
            try:
                _send(connection, {"success": False, "error": str(exc)})
            except BaseException:  # noqa: S110
                # The peer is gone, so there is nobody left to tell about the error.
                pass
        finally:
            connection.close()


class TritonRequestServiceDiscovery:
    """Publish one source's generated request-service credentials locally.

    The discovery socket is intentionally separate from the authenticated request
    service. Its filesystem permissions restrict access to the owner process;
    sinks then use the returned random capability to access pending requests.
    """

    def __init__(self, name: str, credentials: RequestServiceCredentials) -> None:
        """Start credential discovery for a source name.

        Args:
            name: Name of the server state, shared by the server and the
                processes that finish its requests.
            credentials: Generated request-service capability for that source.

        Raises:
            RuntimeError: If another live source already owns `name`.
        """
        self._address = _credential_discovery_address(name)
        self._credentials = credentials
        self._remove_stale_socket()
        try:
            self._listener = Listener(self._address, family="AF_UNIX")
        except OSError as exc:
            raise RuntimeError(
                f"Unable to start request-service discovery for {name!r}"
            ) from exc
        os.chmod(self._address, 0o600)
        self._thread = threading.Thread(
            target=self._serve,
            name=f"triton-request-discovery-{name}",
            daemon=True,
        )
        self._thread.start()

    def _remove_stale_socket(self) -> None:
        try:
            connection = Client(self._address)
        except FileNotFoundError:
            return
        except ConnectionRefusedError:
            os.unlink(self._address)
            return
        except OSError:
            raise
        else:
            connection.close()
            raise RuntimeError(
                f"Request-service discovery is already active at {self._address}"
            )

    def close(self) -> None:
        """Stop discovery and remove its local socket."""
        self._listener.close()
        try:
            os.unlink(self._address)
        except FileNotFoundError:
            pass

    def _serve(self) -> None:
        while True:
            try:
                connection = self._listener.accept()
            except (OSError, EOFError):
                return
            threading.Thread(
                target=self._handle_connection, args=(connection,), daemon=True
            ).start()

    def _handle_connection(self, connection: Any) -> None:
        try:
            _send(
                connection,
                {
                    "address": self._credentials.address,
                    "authkey": base64.b64encode(self._credentials.authkey).decode(
                        "ascii"
                    ),
                },
            )
        finally:
            connection.close()


def request_service_call(
    credentials: RequestServiceCredentials, message: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Send one JSON operation to a service authorized by ``credentials``."""
    try:
        connection = Client(credentials.address, authkey=credentials.authkey)
    except (ConnectionRefusedError, FileNotFoundError, OSError):
        return None
    try:
        _send(connection, message)
        reply = _receive(connection)
    finally:
        connection.close()
    if reply.get("success") is not True:
        raise RuntimeError(reply.get("error", "Request service failed"))
    result = reply.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("Request service returned an invalid response")
    return result


def get_discovered_request_service_credentials(
    source_name: str,
) -> Optional[RequestServiceCredentials]:
    """Retrieve a source's generated request-service capability.

    Args:
        source_name: Name of the server state that owns the request service.

    Returns:
        The source's credentials, or `None` when its discovery service is not
        running in this process namespace.
    """
    try:
        connection = Client(_credential_discovery_address(source_name))
    except (ConnectionRefusedError, FileNotFoundError, OSError):
        return None
    try:
        reply = _receive(connection)
    finally:
        connection.close()
    address = reply.get("address")
    encoded_authkey = reply.get("authkey")
    if not isinstance(address, str) or not isinstance(encoded_authkey, str):
        raise RuntimeError("Request-service discovery returned invalid credentials")
    try:
        authkey = base64.b64decode(encoded_authkey, validate=True)
    except ValueError as exc:
        raise RuntimeError("Request-service discovery returned invalid credentials") from exc
    return RequestServiceCredentials(address, authkey)


def get_process_request_context(
    credentials: RequestServiceCredentials, source_id: int
) -> Optional[Any]:
    """Retrieve context for a pending request using trusted service credentials."""
    result = request_service_call(credentials, {"operation": "context", "source_id": source_id})
    return None if result is None else _decode_context(result["context"])


def resolve_process_request(
    credentials: RequestServiceCredentials, source_id: int, response: Any
) -> bool:
    """Resolve a pending request using trusted service credentials.

    Returns:
        ``True`` when the request was waiting and is now resolved; ``False`` when
        the service cannot be reached or the request is no longer pending.
    """
    result = request_service_call(
        credentials,
        {"operation": "resolve", "source_id": source_id, "response": _encode_response(response)},
    )
    return result is not None and result.get("resolved") is True


def reject_process_request(
    credentials: RequestServiceCredentials, source_id: int, error: BaseException
) -> bool:
    """Reject a pending request using trusted service credentials.

    The exception is represented by its text because exception objects are not
    safe to deserialize across a trust boundary.

    Returns:
        ``True`` when the request was waiting and is now rejected; ``False`` when
        the service cannot be reached or the request is no longer pending.
    """
    result = request_service_call(
        credentials,
        {"operation": "reject", "source_id": source_id, "error": str(error)},
    )
    return result is not None and result.get("rejected") is True
