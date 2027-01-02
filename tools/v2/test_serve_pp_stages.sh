#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Tests of serve_pp_stages.sh with a stand-in for the onecat binary: no card, no model.
# Usage: bash tools/v2/test_serve_pp_stages.sh
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
failures=0
script_pid=

cat >"$work/onecat" <<'FAKE'
#!/usr/bin/env bash
while (($#)); do [[ $1 != --pp-stage ]] || stage=$2; shift; done
echo $$ >"$CASE/stage$stage.pid"
echo "stage $stage loads"
if [[ $stage == "${FAKE_FAIL_STAGE:-}" ]]; then
  sleep "$FAKE_FAIL_AFTER"
  echo "stage $stage: card without enough memory"
  exit 3
fi
if (( stage == 0 )); then
  trap 'sleep "${FAKE_DRAIN_S:-0}"; touch "$CASE/shutdown"; exit 0' TERM
else
  trap 'touch "$CASE/signalled$stage"; exit 143' TERM
fi
until (( stage > 0 )) && [[ -e "$CASE/shutdown" ]]; do sleep 0.1; done
touch "$CASE/clean$stage"
FAKE
chmod +x "$work/onecat"

start() { # <case> [env assignments...]
  export CASE=$work/$1
  shift
  mkdir -p "$CASE/logs"
  env ONECAT_BIN="$work/onecat" ONECAT_PP_MODEL=/model ONECAT_PP_DEVICES=0,1,2 \
    ONECAT_PP_LOG_DIR="$CASE/logs" "$@" bash "$here/serve_pp_stages.sh" 2>>"$CASE/stderr" &
  script_pid=$!
}
started() { # waits until all three stages run
  local i
  for (( i = 0; i < 100; i++ )); do
    [[ -s $CASE/stage0.pid && -s $CASE/stage1.pid && -s $CASE/stage2.pid ]] && return 0
    sleep 0.1
  done
  return 1
}
alive() { # stages of the case that still run
  local f
  for f in "$CASE"/stage*.pid; do kill -0 "$(<"$f")" 2>/dev/null && echo -n "${f##*/} "; done
}
check() { # <description> <command...>
  local what=$1
  shift
  if "$@"; then echo "ok   $what"; else echo "FAIL $what"; failures=$((failures + 1)); fi
}
kill_left() {
  local f
  for f in "$work"/*/stage*.pid; do kill -KILL "$(<"$f")" 2>/dev/null; done
}
trap 'kill_left; rm -rf "$work"' EXIT

start failed_stage FAKE_FAIL_STAGE=1 FAKE_FAIL_AFTER=0.5
wait "$script_pid"
check "a failed stage fails the run" [ $? -eq 1 ]
check "its number and status are named" grep -q "PP stage 1 .* status 3" "$CASE/stderr"
check "its log file is named" grep -qF "$CASE/logs/stage1.log" "$CASE/stderr"
check "its last lines are shown" grep -q "stage 1: card without enough memory" "$CASE/stderr"
start failed_stage FAKE_FAIL_STAGE=1 FAKE_FAIL_AFTER=0.5
wait "$script_pid"
check "the log of the run before is kept" grep -q "enough memory" "$CASE/logs/stage1.log.prev"

start orderly_stop FAKE_DRAIN_S=2
check "stages start" started
sleep 0.5
kill -TERM "$script_pid"
wait "$script_pid"
check "a stop ends with the status of the signal" [ $? -eq 143 ]
check "stage 1 ends on the word of stage 0" [ -e "$CASE/clean1" ]
check "stage 2 ends on the word of stage 0" [ -e "$CASE/clean2" ]
check "no other stage was signalled" [ ! -e "$CASE/signalled1" ]
check "no stage is left" [ -z "$(alive)" ]

start second_signal FAKE_FAIL_STAGE=1 FAKE_FAIL_AFTER=1 FAKE_DRAIN_S=30 ONECAT_PP_STOP_GRACE_S=5
check "stages start" started
sleep 4.5 # stage 1 has failed, the cleanup waits for the draining stage 0
kill -TERM "$script_pid"
wait "$script_pid"
check "a second signal leaves no stage behind" [ -z "$(alive)" ]

start script_killed
check "stages start" started
sleep 0.5
kill -KILL "$script_pid"
wait "$script_pid" 2>/dev/null
sleep 1
check "a killed script leaves no stage behind" [ -z "$(alive)" ]

# As in a release package: the script beside the binary, ONECAT_BIN empty.
here_checkout=$here
mkdir "$work/bin"
cp "$here/serve_pp_stages.sh" "$work/onecat" "$work/bin/"
here=$work/bin
start packaged ONECAT_BIN=
check "the binary beside the script is used" started
kill -TERM "$script_pid" 2>/dev/null
wait "$script_pid"
here=$here_checkout

echo "$failures failure(s)"
(( failures == 0 ))
