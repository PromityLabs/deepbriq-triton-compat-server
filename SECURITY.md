# Security policy

## What the package trusts

deepbriq-triton-compat-server accepts requests from a network, maps memory that its clients name, and hands work to
your code. Each of these has its own boundary.

- **The network.** Anyone who reaches the gRPC port can send inference requests: the package does not authenticate
  them. It listens on `127.0.0.1:8001` by default and refuses an address other than the loopback unless you pass TLS
  credentials (`server_credentials`). `allow_insecure_non_loopback=True` switches that check off; use it only inside a
  private network that already limits who can connect. With TLS, keep the certificate and its key outside the image
  and the source tree, readable only by the server's user, and renew the certificate before it expires.
- **Inference requests** may come from untrusted clients. The server refuses requests whose tensors do not match the
  declared model inputs (unknown, duplicate or missing names), refuses messages above `max_message_bytes` (64 MiB by
  default) and keeps at most 64 requests waiting; a request that gets no answer within `request_timeout_seconds` (60
  by default) ends with an error. Your code still receives the data as the client sent it and must treat it as
  untrusted.
- **Shared memory.** A client that may use shared memory names a POSIX shared-memory object or a CUDA IPC handle, and
  the server opens it with the rights of its own OS user, reads from it and writes into it. Shared-memory calls are
  refused unless you pass `shared_memory_principal_resolver`, which decides who owns a region; an owner sees and uses
  only its own regions. Allow shared memory only for clients that you trust as much as the server's OS user, and in
  containers share the IPC namespace only between the client and the server.
- **The request service** (`state.start_request_service()`) lets another process finish requests. It listens on a
  Unix socket in a new directory that only the server's user can open, and a client must know a random key. The
  `RequestServiceCredentials` that hold the key give full control over waiting requests: pass them only to the process
  that needs them, and never log, store or send them anywhere else.
- **Credential discovery** (`state.start_request_service_discovery()`) publishes the same credentials on a socket in
  the temporary directory, readable by the server's OS user and found from the state name alone. Use it only when every
  process of that user is trusted.
- **Error messages reach the client.** The text of the error that your code passes to `reject`, and the server's own
  validation errors, are sent to the client. They can name regions, sizes and tensor names; do not put secrets in them.

## Known limits

- Inference requests are not authenticated beyond TLS (see `FUTURE.md`).
- The discovery socket is found from the state name alone, so another process of the same OS user can obtain the
  credentials.
- Dependencies are pinned by version in the test environments, not by hash. Every pull request looks up the packages
  of the newest environment in the advisory database (`tests/infra/check_dependencies.sh`) and shows what it finds;
  the oldest environment pins old releases on purpose and is not audited.

## Supported versions

| Version | Security fixes |
|---|---|
| the latest release | yes |
| older releases | no |

## Reporting a vulnerability

Report it privately through the repository's private vulnerability reporting (Security tab, "Report a vulnerability").
Do not open a public issue. Give the version, a description, and a minimal example if you have one.

We acknowledge a report within 5 working days and give an assessment within 30 days. A fix is released as a patch
version, and the advisory is published when the fix is available.
