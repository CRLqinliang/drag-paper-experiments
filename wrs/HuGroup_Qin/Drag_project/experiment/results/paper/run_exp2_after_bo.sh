#!/usr/bin/env bash
# Backward-compatible entry: Exp.2 now runs two cases in parallel.
exec bash "$(cd "$(dirname "$0")" && pwd)/run_exp2_parallel.sh" "$@"
