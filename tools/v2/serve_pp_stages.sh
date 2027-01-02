#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Start every pipeline stage of one pipeline-parallel (PP) run on a single host.
#
# Every stage is its own process: stages 1..PP-1 run as workers in the background (they connect
# to the master and retry for up to 120 s), stage 0 runs as the master that serves HTTP. The
# script waits for the master; when the master ends, when a worker dies, or on SIGTERM/SIGINT
# (a process manager signals only this script), it stops all stages and waits for them. A stop
# with all stages alive goes to stage 0 alone first: it lets open requests finish and then tells
# the other stages to end. When a stage fails, its number, log file and last log lines go to
# stderr. The stages are killed with this script (setpriv --pdeathsig), also on SIGKILL.
#
# Usage:
#   ONECAT_PP_MODEL=<model dir> ONECAT_PP_DEVICES=<cards of all stages> \
#     tools/v2/serve_pp_stages.sh [-- <flags for every stage>]
#
# Environment:
#   ONECAT_PP_MODEL         model directory (config.json, tokenizer); required
#   ONECAT_PP_DEVICES       comma list with the cards of ALL stages in stage order (as many entries
#                           per stage as its width); required. Every stage gets the same list, so
#                           all stages plan the same layer split; a stage runs on the entries that
#                           follow the entries of the stages before it.
#   ONECAT_PP_TP            tensor-parallel size of each stage (default 1); PP size = number of
#                           cards / tp
#   ONECAT_PP_STAGE_TP      instead of ONECAT_PP_TP: comma list with the tensor-parallel width of
#                           every stage, e.g. 1,2,2 for one card, then two stages of two cards; the
#                           widths add up to the number of cards, PP size = number of widths
#   ONECAT_PP_PACK_DIR      per-stage pack directory, with %s standing for the stage number
#                           (e.g. /packs/dsv41-stage%s). Unset: each stage packs into the transparent
#                           cache from ONECAT_PP_MODEL on first start; with that, pre-pack first, as
#                           a worker waits only 120 s for the master (counted from the end of its own
#                           preflight) and the master waits for all workers without limit.
#   ONECAT_BIN              onecat binary (default: the one beside this script, as in a release
#                           package, else crates/target/release/onecat in this checkout)
#   ONECAT_PP_COMMAND       serve (default) or bench
#   ONECAT_PP_MASTER        master address for the stages (default 127.0.0.1:29500)
#   ONECAT_PP_HOST/_PORT    HTTP listener of the master (serve only; defaults 127.0.0.1 and 18000)
#   ONECAT_PP_SERVED_NAME   served model name (serve only; default: the binary's)
#   ONECAT_PP_LOG_DIR       write each worker's output to <dir>/stage<N>.log (default: inherited);
#                           the log of the run before is kept as stage<N>.log.prev
#   ONECAT_PP_STOP_GRACE_S  seconds the stages get to exit on a stop before SIGKILL (default 45).
#                           It has to exceed the drain timeout of stage 0 (--drain-timeout-s,
#                           default 30) plus 10 s of teardown, and whatever stops this script has
#                           to wait longer still.
#
# Flags after "--" go to every stage, so all stages plan with the same flags (--max-context,
# --max-concurrency, --prefill-chunk, --kv-codec, --gpu-memory-util, --mtp-steps, ...). The
# environment is inherited by every stage: NCCL_* variables, CUDA_DEVICE_ORDER, LD_LIBRARY_PATH
# and the library directories (ONECAT_BACKEND_LIB_DIR, ONECAT_SM70_LIB_DIR, ONECAT_SM75_LIB_DIR)
# apply to all of them. Leave CUDA_VISIBLE_DEVICES unset: the card numbers are those of the CUDA
# runtime, and one process must see the cards of its own stage.
#
# Every stage loads the backend library of its own cards. On a host with cards of different
# architectures leave ONECAT_BACKEND_LIB unset: it names one library for every stage.
set -euo pipefail

(( BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1) )) ||
  { echo "bash >= 5.1 required (wait -n -p)" >&2; exit 2; }
case "${1:-}" in
  -h | --help) sed -n '3,/^set -euo/p' "$0" | sed '$d;s/^# \{0,1\}//'; exit 0 ;;
  --) shift ;;
  "") ;;
  *) echo "Unexpected argument '$1', see --help" >&2; exit 2 ;;
esac
common_args=("$@")

here=$(cd "$(dirname "$0")" && pwd)
bin=${ONECAT_BIN:-$here/onecat}
[[ -n "${ONECAT_BIN:-}" || -e "$bin" ]] || bin=$(dirname "$(dirname "$here")")/crates/target/release/onecat
model=${ONECAT_PP_MODEL:?set the model directory}
devices=${ONECAT_PP_DEVICES:?set the cards of all stages, e.g. 1,3,4,0,2}
stage_tp=${ONECAT_PP_STAGE_TP:-}
[[ -z "$stage_tp" || -z "${ONECAT_PP_TP:-}" ]] ||
  { echo "Set ONECAT_PP_TP or ONECAT_PP_STAGE_TP, not both" >&2; exit 2; }
tp=${ONECAT_PP_TP:-1}
command=${ONECAT_PP_COMMAND:-serve}
master=${ONECAT_PP_MASTER:-127.0.0.1:29500}
pack_template=${ONECAT_PP_PACK_DIR:-}
log_dir=${ONECAT_PP_LOG_DIR:-}
grace=${ONECAT_PP_STOP_GRACE_S:-45}

[[ -x "$bin" ]] || { echo "Binary $bin is not executable" >&2; exit 1; }
command -v setpriv >/dev/null || { echo "setpriv (util-linux) is required" >&2; exit 1; }
[[ "$command" == serve || "$command" == bench ]] ||
  { echo "ONECAT_PP_COMMAND must be serve or bench" >&2; exit 2; }
[[ -z "$pack_template" || "$pack_template" == *%s* ]] ||
  { echo "ONECAT_PP_PACK_DIR needs %s for the stage number" >&2; exit 2; }
IFS=, read -ra cards <<<"$devices"
if [[ -n "$stage_tp" ]]; then
  IFS=, read -ra widths <<<"$stage_tp"
  width_sum=0
  for width in "${widths[@]}"; do width_sum=$(( width_sum + width )); done
  (( width_sum == ${#cards[@]} )) ||
    { echo "Stage widths $stage_tp add up to $width_sum cards, ONECAT_PP_DEVICES lists ${#cards[@]}" >&2; exit 2; }
  pp=${#widths[@]}
  shape_args=(--stage-tp "$stage_tp")
else
  (( tp >= 1 && ${#cards[@]} % tp == 0 )) ||
    { echo "${#cards[@]} cards do not divide into stages of tp=$tp" >&2; exit 2; }
  pp=$(( ${#cards[@]} / tp ))
  shape_args=(--tp "$tp" --pp "$pp")
fi
(( pp >= 2 )) || { echo "Need at least two stages (got $pp)" >&2; exit 2; }
[[ -z "$log_dir" ]] || mkdir -p "$log_dir"

stage_args() { # <stage>
  local stage=$1
  printf '%s\n' "$command" --model "$model" "${shape_args[@]}" --devices "$devices" \
    --pp-stage "$stage" --pp-master "$master"
  [[ -z "$pack_template" ]] || printf '%s\n' --pack-dir "${pack_template//%s/$stage}"
}

pids=()
stage_pids=() # indexed by stage
master_pid=

start_stage() { # <stage> <arguments...>
  local stage=$1 log
  shift
  if [[ -n "$log_dir" ]] && (( stage > 0 )); then
    log=$log_dir/stage$stage.log
    [[ ! -f "$log" ]] || mv -f -- "$log" "$log.prev"
    setpriv --pdeathsig KILL "$bin" "$@" >"$log" 2>&1 &
  else
    setpriv --pdeathsig KILL "$bin" "$@" &
  fi
  stage_pids[stage]=$!
  pids+=("$!")
}

wait_for_exit() { # <deadline> <pids...>
  local deadline=$1 pid
  shift
  for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 0.2; done
  done
}

# shellcheck disable=SC2317 # runs from the traps
stop_all() {
  # A second signal must not cut the cleanup short.
  trap '' INT TERM
  trap - EXIT
  local pid all_alive=1 master_status=0 deadline=$((SECONDS + grace))
  for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || all_alive=0; done
  if [[ -n "$master_pid" ]] && (( all_alive )); then
    kill -TERM "$master_pid" 2>/dev/null || true
    wait_for_exit "$deadline" "$master_pid"
    if ! kill -0 "$master_pid" 2>/dev/null; then
      wait "$master_pid" 2>/dev/null || master_status=$?
      # After a clean end the other stages are tearing down: give them the 10 s they may take.
      (( master_status != 0 )) ||
        wait_for_exit $(( SECONDS + 10 < deadline ? SECONDS + 10 : deadline )) "${pids[@]}"
    fi
  fi
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  wait_for_exit "$deadline" "${pids[@]}"
  for pid in "${pids[@]}"; do
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}

report_stage() { # <stage> <status>
  local stage=$1 log
  log=$log_dir/stage$stage.log
  if [[ -n "$log_dir" ]] && (( stage > 0 )); then
    echo "PP stage $stage (pid ${stage_pids[stage]}) ended with status $2; log $log, last lines:" >&2
    tail -n 20 -- "$log" | sed "s/^/  stage $stage: /" >&2
  else
    echo "PP stage $stage (pid ${stage_pids[stage]}) ended with status $2; its output is above" >&2
  fi
}

trap stop_all EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for (( stage = 1; stage < pp; stage++ )); do
  mapfile -t args < <(stage_args "$stage")
  start_stage "$stage" "${args[@]}" "${common_args[@]}"
done

mapfile -t args < <(stage_args 0)
if [[ "$command" == serve ]]; then
  args+=(--host "${ONECAT_PP_HOST:-127.0.0.1}" --port "${ONECAT_PP_PORT:-18000}")
  [[ -z "${ONECAT_PP_SERVED_NAME:-}" ]] || args+=(--served-name "$ONECAT_PP_SERVED_NAME")
fi
start_stage 0 "${args[@]}" "${common_args[@]}"
master_pid=${stage_pids[0]}

# The first stage to end decides: the master ends the run with its own status, a worker that
# dies leaves the master without a stage, so the run fails.
finished=
status=0
wait -n -p finished "${pids[@]}" || status=$?
if [[ "$finished" == "$master_pid" ]] && (( status == 0 )); then
  exit 0
fi

# A stage that failed may have taken others with it: give them a moment to end, then report
# every stage that ended on its own.
wait_for_exit $((SECONDS + 2)) "${pids[@]}"
for (( stage = 0; stage < pp; stage++ )); do
  pid=${stage_pids[stage]}
  if [[ "$pid" == "$finished" ]]; then
    report_stage "$stage" "$status"
  elif ! kill -0 "$pid" 2>/dev/null; then
    other=0
    wait "$pid" 2>/dev/null || other=$?
    (( other == 0 )) || report_stage "$stage" "$other"
  fi
done
[[ "$finished" != "$master_pid" ]] || exit "$status"
echo "stopping all PP stages" >&2
exit 1
