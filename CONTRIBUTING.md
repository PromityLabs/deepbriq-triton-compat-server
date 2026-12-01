# Contributing to deepbriq-triton-compat-server

Thank you for helping. Changes come in as pull requests on GitHub, and GitHub Actions tests every pull request on the
oldest and the newest versions we support. How to *use* the package is in the [README](README.md).

## 1. The workflow

1. Fork the repository on GitHub and make a branch in your fork. Keep the change small: one thing per pull request.
2. Set up and run the tests (section 2).
3. Change the code and write a test for it (sections 3 and 4).
4. Push the branch and open a pull request against `master`. Say what changed and why.
5. The pull request runs the checks of section 5. When one fails, its log names the failing test; section 4 says how
   to run it on your machine.

## 2. Set up (5 minutes)

You need [uv](https://docs.astral.sh/uv/). It builds each test environment on first use and downloads the Python
version that the environment names, so nothing else has to be installed.

```
git clone https://github.com/<your account>/deepbriq-triton-compat-server
cd deepbriq-triton-compat-server
tests/infra/run_tests.sh tritonclient-latest
```

The last command runs about 60 tests in a few seconds. On a machine without a GPU, the three CUDA tests are skipped.
If the tests pass, your setup works.

## 3. Write the change

Write the code the way the surrounding code is written:

- the style that `tests/infra/check_static.sh` checks (ruff, configured in `pyproject.toml`; lines up to 100 characters);
- type hints on every function;
- a Google-style docstring on every module, class and function: what it does and where it fits, then its arguments,
  return value and exceptions.

A good test can fail: its data must separate the right answer from the wrong ones. Write the test for a bug before you
fix it, and check that it fails without the fix.

## 4. The tests

| Path | What it holds |
|---|---|
| `tests/test_runtime.py` | the tests that need no GPU: the gRPC calls, the request service, tensor decoding, shared memory (with fakes for CUDA) |
| `tests/test_cuda_integration.py` | real CUDA IPC between two processes; skipped without a GPU |
| `tests/envs/` | one file per test environment, pinning every package; the first line names its Python |
| `tests/infra/` | the scripts that run the tests and the checks; each one explains itself in its first lines |

The environments:

| File | What it tests |
|---|---|
| `tritonclient-2.69.txt` | the oldest supported releases, the lower bounds in `pyproject.toml` |
| `tritonclient-latest.txt` | the newest tested releases |

Run the tests with `tests/infra/run_tests.sh <environment> [pytest arguments]`, for example
`tests/infra/run_tests.sh tritonclient-2.69 tests/test_runtime.py -k cuda`. Add `-rs` to see why tests were skipped.

To move an environment to newer releases, install the wanted versions into a fresh environment and write its
`uv pip freeze` (without the package itself) below the comment lines of the file. When a lower bound in
`pyproject.toml` changes, the oldest environment changes with it.

## 5. What a pull request checks

The workflow `.github/workflows/ci.yml` runs these jobs, also for pull requests from forks (without secrets and with
a read-only token):

| Job | What it checks |
|---|---|
| `environments` | lists the files of `tests/envs/`: adding or removing a file there changes what `unit` tests |
| `static` | ruff (`check_static.sh`); builds the wheel and the sdist, checks them with `twine`, installs the wheel into a fresh environment and runs the tests against it (`check_wheel.sh`); lists known advisories of the newest environment's packages (`check_dependencies.sh`, shown, never failing) |
| `unit` | the tests, once for each environment |

All of them run on your machine with the same scripts.

## 6. For maintainers

**CUDA tests.** GitHub's runners have no GPU, so before a release the tests run on a machine with an NVIDIA GPU, in
every environment, where the CUDA tests must pass and not skip:

```
nvidia-smi
for file in tests/envs/*.txt; do tests/infra/run_tests.sh "$(basename "$file" .txt)" -rs; done
```

**Release to PyPI.**

1. Set `__version__` in `src/deepbriq_triton_compat_server/__init__.py` and merge it to `master`.
2. Tag that commit `v<version>` (for example `v0.1.0`) and push the tag.
3. The workflow runs the same jobs as for a pull request. When they all pass, the job `publish` checks that the tag
   matches the version and uploads the wheel and sdist that the `static` job checked.
