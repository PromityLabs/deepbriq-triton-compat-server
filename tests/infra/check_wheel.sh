#!/usr/bin/env bash
# Build the wheel and the sdist, check them, and run the tests against the installed wheel instead of src/.
#
# Usage: tests/infra/check_wheel.sh <environment>
#   <environment>  a file of tests/envs/ without ".txt"; it supplies the dependencies and the test tools. The package
#                  itself comes from the wheel only.
#
# Everything is written to build/wheel/, which is recreated on every run. build/wheel/dist/ holds the files that a
# release uploads.
set -euo pipefail
cd "$(dirname "$0")/../.."

environment="${1:?usage: check_wheel.sh <environment>}"
requirements="$PWD/tests/envs/$environment.txt"
python_version="$(sed -n '1s/^# python //p' "$requirements")"
work="$PWD/build/wheel"
rm -rf "$work"
mkdir -p "$work/run"

# 1. Build and check. The licence files and the documents that the README refers to must travel with the sdist.
uv build --out-dir "$work/dist"
uvx twine@7.0.0 check "$work"/dist/*
# The listing is read once: piping tar into grep -q kills tar with SIGPIPE, which pipefail reports as a failure.
sdist_listing="$(tar -tzf "$work"/dist/*.tar.gz)"
for document in README.md LICENSE NOTICE SECURITY.md FUTURE.md; do
    grep -q "/$document$" <<< "$sdist_listing" || { echo "the sdist lacks $document" >&2; exit 1; }
done

# 2. Install the wheel into a fresh environment and run the tests from a copy without src/, so only the wheel can
#    provide the package.
wheels=("$work"/dist/*.whl)
cp -r tests pyproject.toml "$work/run/"
cd "$work/run"
uv run --no-project --isolated --python "$python_version" --with-requirements "$requirements" --with "${wheels[0]}" \
    bash -c '
        python -c "
import deepbriq_triton_compat_server as package
print(\"testing\", package.__file__)
assert \"site-packages\" in package.__file__, \"the package does not come from the installed wheel\"
" && python -m pytest -p no:cacheprovider --no-cov -q tests'
