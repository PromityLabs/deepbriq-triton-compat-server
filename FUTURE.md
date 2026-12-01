# Open items and direction

What the package does not do yet. Each item says why it is open and what a solution would involve.

## Security and robustness

| Item | Why it is open | Direction |
|---|---|---|
| Client authentication | Anyone who reaches the port can send inference requests; TLS encrypts the connection but does not say who the client is | Derive the client's identity from a TLS client certificate or a header, and use it for inference requests as well as for shared-memory owners |
| Credential discovery | The discovery socket is found from the state name alone, so any process of the same OS user can obtain the request-service credentials | Pass the credentials explicitly where possible; otherwise put the socket in a directory that only the intended processes can open |
| Request-service threads | After `close()`, the two threads of the request service and its discovery keep waiting for connections. They do not keep the process alive, but every restart of a server inside a long-running process leaves two more behind | Wake them when the socket closes, and join them in `close()` |
| Hash-pinned environments | The environment files pin versions, not hashes | Write them with hashes and install with `--require-hashes` |

## Protocol

| Item | Direction |
|---|---|
| Streaming inference (`ModelStreamInfer`) | Needed for models that answer in several parts; it changes how a request waits for its answer |
| Model configuration and statistics | Answer `ModelConfig` from the declared tensors, and count requests and timings for `ModelStatistics` |
| Several models per server | One server serves one model signature today |

## Code

- `runtime.py` holds the waiting requests, the tensor decoding and both kinds of shared memory. Split it into one
  module per part once the public API is fixed.

## Project

- The CUDA tests have no hosted pipeline: GitHub's runners have no GPU, so the maintainers run them before a release.
