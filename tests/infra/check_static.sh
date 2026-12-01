#!/usr/bin/env bash
# Static analysis with ruff: the rules set in pyproject.toml (pycodestyle, pyflakes and the bandit security rules).
#
# Usage: tests/infra/check_static.sh [path ...]     (default: the whole repository)
# Exit status 0 when ruff finds nothing. A finding that is accepted on purpose carries a "# noqa: <rule>" comment
# with its reason, next to the code.
set -euo pipefail
cd "$(dirname "$0")/../.."

uvx ruff@0.17.6 check --no-cache "${@:-.}"
