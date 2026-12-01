#!/usr/bin/env bash
# Run the tests in one pinned test environment.
#
# Usage: tests/infra/run_tests.sh <environment> [pytest arguments ...]
#   <environment>  a file of tests/envs/ without ".txt", for example tritonclient-2.69. The file pins every package,
#                  and its first line ("# python 3.12") names the Python version.
#
# uv builds the environment from the file on first use and keeps it in its cache; it downloads the Python version
# when the machine lacks it. The package is installed from src/ in editable mode. The GPU tests skip themselves on a
# machine without a CUDA device.
#
# To move an environment to newer releases, install the wanted versions into a fresh environment and write its
# "uv pip freeze" (without the package itself) below the comment lines of the file.
set -euo pipefail
cd "$(dirname "$0")/../.."

environment="${1:?usage: run_tests.sh <environment> [pytest arguments ...]}"
shift
requirements="tests/envs/$environment.txt"
python_version="$(sed -n '1s/^# python //p' "$requirements")"
if [[ -z "$python_version" ]]; then
    echo "the first line of $requirements must name the Python version, for example: # python 3.12" >&2
    exit 1
fi

uv run --no-project --python "$python_version" --with-requirements "$requirements" --with-editable . \
    python -m pytest -p no:cacheprovider "$@"
