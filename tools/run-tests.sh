#!/usr/bin/env bash
# Run the agent test suite from tgstation-agent/.
#
# Some hosts have a broken uv-managed Python whose venv prefix does not resolve,
# so .venv/bin/python cannot find its own site-packages. When that happens, export
# the venv's site-packages via PYTHONPATH as a workaround. On healthy environments
# this script is a plain pytest run.
set -eu

cd "$(dirname "${BASH_SOURCE[0]}")/../agent"

if [[ ! -x .venv/bin/python ]]; then
    echo "error: agent/.venv not found; create it (python3 -m venv .venv) and install requirements-dev.txt" >&2
    exit 1
fi

# If the venv python can't import pytest, add its site-packages via PYTHONPATH.
if ! .venv/bin/python -c "import pytest" >/dev/null 2>&1; then
    for sp in .venv/lib/python*/site-packages; do
        [[ -d "$sp" ]] && PYTHONPATH="$PWD/$sp${PYTHONPATH:+:$PYTHONPATH}"
    done
    export PYTHONPATH
fi

exec .venv/bin/python -m pytest -q "$@"
