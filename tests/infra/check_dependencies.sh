#!/usr/bin/env bash
# List the known advisories of the packages of one test environment (pip-audit).
#
# Usage: tests/infra/check_dependencies.sh <environment>     (a file of tests/envs/ without ".txt")
# Exit status 1 when an advisory is found. CI runs it on the newest environment and does not stop on it: an advisory
# in a dependency is worth seeing, but it is not a fault of the change under test. The oldest environment pins old
# releases on purpose and is not audited. Needs network access to the advisory service.
set -euo pipefail
cd "$(dirname "$0")/../.."

environment="${1:?usage: check_dependencies.sh <environment>}"
uvx pip-audit@2.10.1 --no-deps --disable-pip --desc off -r "tests/envs/$environment.txt"
