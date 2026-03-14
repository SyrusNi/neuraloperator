#!/bin/bash

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <jobid> [jobid ...] [--interval N] [--tail N]"
  exit 1
fi

INTERVAL=30
TAIL_LINES=20
JOB_IDS=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --interval)
      INTERVAL="$2"
      shift 2
      ;;
    --tail)
      TAIL_LINES="$2"
      shift 2
      ;;
    *)
      JOB_IDS+=("$1")
      shift
      ;;
  esac
done

all_done() {
  local output
  output=$(sacct -j "$(IFS=,; echo "${JOB_IDS[*]}")" \
    --format=JobID,State -P 2>/dev/null || true)

  if [ -z "$output" ]; then
    return 1
  fi

  if echo "$output" | awk -F'|' '
    NR == 1 { next }
    $1 ~ /\.batch$/ { next }
    $2 ~ /^(PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED)$/ { found = 1 }
    END { exit(found ? 0 : 1) }
  '; then
    return 1
  fi

  return 0
}

print_status() {
  echo
  echo "===== $(date '+%F %T') ====="
  squeue -j "$(IFS=,; echo "${JOB_IDS[*]}")" \
    -o '%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R' 2>/dev/null || true
  echo
  sacct -j "$(IFS=,; echo "${JOB_IDS[*]}")" \
    --format=JobID,JobName,State,ExitCode,Elapsed -P 2>/dev/null || true
  echo

  local jobid
  for jobid in "${JOB_IDS[@]}"; do
    local run_dir
    run_dir=$(find -L experiments -maxdepth 1 -type d \( -name "${jobid}-*" -o -name "*-${jobid}" -o -name "*-${jobid}-*" \) | head -n 1)

    echo "--- job ${jobid} ---"
    if [ -z "$run_dir" ]; then
      echo "run_dir: not found"
      continue
    fi

    echo "run_dir: ${run_dir}"

    if [ -f "${run_dir}/stdout.log" ]; then
      echo "[stdout.log]"
      tail -n "$TAIL_LINES" "${run_dir}/stdout.log"
    else
      echo "[stdout.log] not found"
    fi

    if [ -f "${run_dir}/stderr.log" ]; then
      echo "[stderr.log]"
      tail -n "$TAIL_LINES" "${run_dir}/stderr.log"
    else
      echo "[stderr.log] not found"
    fi
    echo
  done
}

while true; do
  print_status
  if all_done; then
    echo "All jobs reached terminal state."
    exit 0
  fi
  sleep "$INTERVAL"
done
