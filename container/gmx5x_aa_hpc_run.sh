#!/usr/bin/env bash
# AA-V2 entry point. exec keeps the scheduler and simulation on one PID.
# The engine publishes a synced checkpoint before returning 99 on preemption.
set -euo pipefail
bin=${GMX5X_AA_BIN:-"$(cd -- "$(dirname -- "$0")" && pwd -P)/gmx5x_aa_v2"}
if [[ ! -x "$bin" || -d "$bin" ]]; then
    printf 'AA-V2 executable unavailable at %s\n' "$bin" >&2
    exit 127
fi
case "${1:-help}" in
    help|--help|-h) exec "$bin" --help ;;
    mdrun) shift ;;
esac

mode='' mdp=0 auto=1 guard=1
args=("$@")
for ((i=0; i<${#args[@]}; ++i)); do
    case "${args[i]}" in
        --mode) mode=${args[i+1]:-} ;;
        --mdp) mdp=1 ;;
        --auto-resume|--resume|--cpi|-cpi) auto=0 ;;
        --same-sm) guard=0 ;;
    esac
done
if ((guard)); then args+=(--same-sm); fi
if [[ -z "$mode" ]]; then
    if ((mdp)); then mode=md; else mode=g0; fi
fi
if ((auto)) && [[ "$mode" != g0 && "$mode" != bench ]]; then
    args+=(--auto-resume)
fi
exec "$bin" "${args[@]}"
