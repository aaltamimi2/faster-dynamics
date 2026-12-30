#!/usr/bin/env bash
# run.sh PREFIX: SOLIS's run_models.sh, under the name that the kit looks for
exec bash "$(dirname "$0")/run_models.sh" "$@"
