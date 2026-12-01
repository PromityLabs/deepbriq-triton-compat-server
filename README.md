<p align="center">
  <img src="https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/docs/deepbriq.png?raw=true" alt="deepbriq" width="420">
</p>

<h3 align="center">A Triton gRPC endpoint for the inference code you already have.</h3>

<p align="center">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-e0643a">
  <img alt="Licence Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-f08a5d">
  <img alt="Protocol: Triton gRPC" src="https://img.shields.io/badge/speaks-Triton%20gRPC-2b2b33">
</p>

---

**deepbriq-triton-compat-server** is a Python library that lets your own Python code answer requests sent to an
NVIDIA [Triton Inference Server](https://github.com/triton-inference-server/server). It opens a gRPC endpoint that
speaks the inference part of Triton's protocol, hands every request to your code as NumPy arrays, and sends your
result back as a Triton response.

```python
server = TritonCompatGrpcServer(state_name="doubler", model_name="doubler", model_inputs=..., model_outputs=...)

pending = server.state.dequeue()                    # a Triton request, its inputs as NumPy arrays
server.state.resolve(pending.source_id, response)   # your answer goes back to the client
```

Why this is useful: many programs already know how to talk to a Triton server (client libraries, applications, test
tools). With this library they can talk to your code without any change on their side. The library runs no model
itself, so your code decides what a request means: it can run a model, feed a processing pipeline, or pass the data
on to another service.

```
 Triton client ──gRPC──▶ TritonCompatGrpcServer ──▶ TritonServerState ──▶ your code
 (for example                                       queue of pending       (a thread, or
  tritonclient)  ◀──────── Triton response ◀──────── requests  ◀───────    another process)
                                                                 resolve / reject
```

See the demo:

https://github.com/user-attachments/assets/71227cdf-e4de-4866-a6e6-0e94255a5f37


## What you get

| If you need to… | the library… |
|---|---|
| answer Triton clients without changing them | handles `ModelInfer`, server and model readiness, model metadata and the shared-memory calls as a Triton server does, so `tritonclient` and other Triton clients work as they are. The full list is under [Supported calls](#supported-calls). |
| receive large tensors quickly | takes data from the request itself, from system shared memory or from GPU (CUDA) shared memory. A numeric CUDA input reaches your code as a DLPack tensor on the GPU, without a copy to the host. |
| answer from another process | lets your code answer in a thread of the server's process, or in another process through a local socket that only the holder of a random key can use. |
| run the endpoint safely | listens only on `127.0.0.1` unless you give it TLS credentials. It accepts messages up to 64 MiB, keeps at most 64 requests waiting, ends a request that got no answer within 60 seconds with an error, and checks every shared-memory access against the registered region. [SECURITY.md](https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/SECURITY.md) explains the details. |
| keep working when `tritonclient`, `grpcio` or `numpy` is upgraded | is tested against the oldest supported and the newest releases of each of them. GitHub Actions runs the tests on every change; the CUDA tests run on a machine with a GPU before a release. |

## Install

You need Python 3.12 or newer. For data sent in the request or through system shared memory, one command is enough:

```
pip install deepbriq-triton-compat-server
```

To also accept CUDA shared memory, install the `cuda` extra. It needs an NVIDIA driver on the machine:

```
pip install "deepbriq-triton-compat-server[cuda]"
```

The library imports the CUDA bindings only when a client registers or uses CUDA shared memory, so the first command
is enough on a machine without a GPU.

## Quick start

This example builds a server that looks like a Triton model called `doubler`, your code that doubles every number it
receives, and a Triton client that calls it. Everything runs in one Python file on the CPU. The client uses
`tritonclient[grpc]`, which the library installs.

### 1. Start the server

The server needs to know the name of the model and the name, data type and shape of each of its tensors. `-1` in a
shape means "any size". The server starts listening on `127.0.0.1:8001`, the usual gRPC port of Triton; pass
`bind_address` to use another.

```python
import threading

import numpy as np
import tritonclient.grpc as grpcclient

from deepbriq_triton_compat_server import (
    PreparedInferResponse,
    PreparedOutputTensor,
    TritonCompatGrpcServer,
)

server = TritonCompatGrpcServer(
    state_name="doubler",
    model_name="doubler",
    model_inputs=[{"name": "INPUT", "datatype": "FP32", "shape": [-1, 4]}],
    model_outputs=[{"name": "OUTPUT", "datatype": "FP32", "shape": [-1, 4]}],
)
state = server.state
```

### 2. Answer the requests

Your code takes the requests one by one from `state`, the queue of the server. `state.dequeue()` waits for the next
request; its inputs are NumPy arrays, keyed by name. `state.resolve` sends the answer back to the client that is
waiting for it. `requested_outputs` passes on which outputs the client asked for and where it wants them (in the
response, or in its shared memory).

Here the code runs in a thread of the same process.

```python
def answer_requests():
    while True:
        pending = state.dequeue()
        request = pending.request
        result = request.inputs["INPUT"] * 2

        state.resolve(
            pending.source_id,
            PreparedInferResponse(
                model_name=request.model_name,
                model_version=request.model_version,
                request_id=request.grpc_request_id,
                outputs=[PreparedOutputTensor("OUTPUT", result, "FP32")],
                requested_outputs={output.name: output for output in request.requested_outputs},
            ),
        )


threading.Thread(target=answer_requests, daemon=True).start()
state.set_sink_ready(True)
```

Until `set_sink_ready(True)`, the server reports itself as not ready and refuses inference requests, so no request
waits for code that is not running yet.

### 3. Call it like a Triton server

The client is the usual `tritonclient`; it cannot tell that no Triton server is behind the address.

```python
client = grpcclient.InferenceServerClient("127.0.0.1:8001")
data = np.arange(8, dtype=np.float32).reshape(2, 4)
inputs = [grpcclient.InferInput("INPUT", list(data.shape), "FP32")]
inputs[0].set_data_from_numpy(data)

result = client.infer("doubler", inputs)
print(result.as_numpy("OUTPUT"))    # [[ 0.  2.  4.  6.]  [ 8. 10. 12. 14.]]

client.close()
server.stop().wait()
```

## Recipes

Each recipe changes a line or two of the quick start, or adds one.

**Report a failure to the client.** Call `state.reject(pending.source_id, error)` instead of `resolve`. The client
receives a gRPC error with the text of `error`. Do not put secrets into that text: the client sees it.

**Take the tensor signature from a Triton model repository.** If the model already has a `config.pbtxt`, read it
instead of writing the lists by hand:

```python
from deepbriq_triton_compat_server import load_model_metadata_from_repository

name, platform, inputs, outputs = load_model_metadata_from_repository("/path/to/model_repository", "doubler")
server = TritonCompatGrpcServer(
    state_name=name, model_name=name, model_platform=platform, model_inputs=inputs, model_outputs=outputs
)
```

**Allow shared memory.** Shared-memory calls are refused until you say who owns a region:
`shared_memory_principal_resolver` maps the gRPC context of a call to an owner name, and each owner sees only its own
regions. When every client of the server is trusted the same way (for example, all of them run on the same machine
under the same user), one owner for all is enough: `shared_memory_principal_resolver=lambda context: "local"`.
The client then registers its regions with the usual Triton calls, and a request can name them for its inputs and
outputs.

**Finish a request in another process.** Call `credentials = state.start_request_service()` in the server's process,
and pass `credentials` only to the trusted process, for example as an argument when you start it. That process
completes a request with `resolve_process_request(credentials, source_id, response)` or
`reject_process_request(credentials, source_id, error)`, and can read the request's output choices with
`get_process_request_context(credentials, source_id)`. The data of a request still comes from `state.dequeue()` in
the server's process; pass it on together with `source_id`.

**Accept clients from other machines.** Pass TLS credentials made with `grpc.ssl_server_credentials(...)` as
`server_credentials`, and a `bind_address` such as `0.0.0.0:8001`. Without credentials the server refuses to listen
on an address other than the loopback. Inside a private network that you trust, for example between the containers
of one application, you can pass `allow_insecure_non_loopback=True` instead;
[SECURITY.md](https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/SECURITY.md) says when that is
safe.

**Send large tensors.** A request or answer of up to 64 MiB travels in the gRPC message; pass `max_message_bytes`
for a larger limit, or send the data through shared memory, which does not count.

**Give slow models more time.** `request_timeout_seconds` (60 by default) is how long a request may wait for its
answer before the client gets an error.

**Stop cleanly.** Call `state.set_sink_ready(False)` first: new requests are then refused with `UNAVAILABLE`, and
requests already waiting can still finish. Then call `server.stop(grace)`, which waits up to `grace` seconds for them
and closes the registered shared memory.

## How tensors travel

**Inputs.** For each input the server takes the data from the first of these that the request gives:

1. a registered shared-memory region named in the input's `shared_memory_region` parameter;
2. the input's entry in `raw_input_contents`;
3. the typed contents of the input in the request.

Inputs from system shared memory are copied into NumPy arrays. Numeric inputs from CUDA shared memory become
`SharedMemoryTensor` objects, which a CUDA-aware library reads through DLPack (for example `torch.from_dlpack`)
without a copy. CUDA inputs of type `BYTES` are decoded like the others. Every shared-memory input must state its
`shared_memory_byte_size`, and the server checks it against the registered region.

A request names every dimension of its inputs (no `-1`), and numeric data must have exactly the size that its shape
and type give, in the request as in shared memory.

**Outputs.** An output goes back in the response unless the client asked for it in a registered region. `BYTES`
outputs use Triton's length-prefixed format; numbers are written as contiguous bytes. The server checks the size of
the client's region before it writes.

## Supported calls

| Call | What it does |
|---|---|
| `ModelInfer` | Queues the request and waits for your answer. |
| `ServerLive` | Returns `true` while the server runs. |
| `ServerReady`, `ModelReady` | Return whether your code has set `set_sink_ready(True)` (and, for `ModelReady`, whether the name and version match). |
| `ServerMetadata` | Returns `deepbriq-triton-compat-server` and the package version. |
| `ModelMetadata` | Returns the configured model name, platform and tensors. |
| System and CUDA shared memory: register, unregister, status | Manage the regions of the calling owner (see the recipe above). |
| `ModelStreamInfer`, model configuration and statistics, repository, trace and log settings | Return `UNIMPLEMENTED`. |

## Troubleshooting

**A request never completes, or ends with a timeout.** Every request waits until your code calls `resolve` or
`reject` for it, at most `request_timeout_seconds`. Check that your code has called `set_sink_ready(True)`, takes
requests from the same `state_name`, and answers every request it takes, also when it fails.

**`PERMISSION_DENIED: Shared memory requires an authenticated principal`.** The server was started without
`shared_memory_principal_resolver`; see the recipe "Allow shared memory".

**A shared-memory region is not registered.** The client must register the region with Triton's system or CUDA
shared-memory call before a request names it, under the same owner. A system region and a CUDA region cannot have the
same name.

**CUDA import or IPC errors.** Install the `cuda` extra and check that the process sees a GPU (`nvidia-smi`) and that
the IPC handle belongs to the registered device. In containers, the client and the server must share the IPC
namespace. Without CUDA IPC, use system shared memory or send the data in the request.

**The client reads other tensor metadata than it expects.** Compare the `name`, `datatype` and `shape` you gave the
server with the client's request, or read the model's `config.pbtxt` with `load_model_metadata_from_repository`.

**`RuntimeError: Unable to bind Triton gRPC server to 127.0.0.1:8001`.** Another program already uses the port, often
a real Triton server. Stop it, or pass another `bind_address`, such as `127.0.0.1:8011`.

**`RESOURCE_EXHAUSTED: Too many pending inference requests`.** 64 requests are already waiting for an answer, so
your code answers more slowly than the requests arrive. Answer faster (for example with more threads that call
`dequeue`), or let the clients send fewer requests at a time. The limit of 64 cannot be changed.

**`No module named 'pkg_resources'` when a client imports `tritonclient.utils.cuda_shared_memory`.** `tritonclient`
2.69 to 2.71 need `setuptools<82` for this module. Install it on the client's side, or a newer `tritonclient`. The
server itself does not use this module.

## Learn more

| Page | What it covers |
|---|---|
| [CONTRIBUTING.md](https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/CONTRIBUTING.md) | How to set up, test and change the package |
| [SECURITY.md](https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/SECURITY.md) | What the package trusts, how to deploy it safely, how to report a vulnerability |
| [FUTURE.md](https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/FUTURE.md) | What the package does not do yet, and where it is going |

## Licence

Apache License 2.0, see [LICENSE](https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/LICENSE) and [NOTICE](https://github.com/PromityLabs/deepbriq-triton-compat-server/blob/master/NOTICE).
Triton Inference Server is a project of NVIDIA; this package is not affiliated with or endorsed by NVIDIA.

<p align="center">Made with 💙 by <a href="https://promity.com/" target="_blank">Promity sp. z o. o.</a></p>
