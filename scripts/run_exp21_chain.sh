#!/usr/bin/env bash
# Auto-chain phase 2: wait for the Exp 20 chain (run_exp_chain.sh, PID 26917) to
# finish, then run Exp 21 (speed-aug control for mel_cnn). Logs to the same file.

set -u

PROJ="/home/mazin/Development/wavenet_research/wavenet_research"
cd "$PROJ"

LOG="$PROJ/results/exp_chain_log.txt"
PID_CHAIN1=26917   # the Exp 20 chain currently running

ts() { date +'%Y-%m-%d %H:%M:%S'; }
is_alive() { kill -0 "$1" 2>/dev/null; }

{
echo
echo "============================================================"
echo "[$(ts)] === Exp 21 chain (phase 2) starting ==="
echo "[$(ts)] Watching PID: chain1=$PID_CHAIN1 (Exp 20 chain)"
echo "============================================================"
} >> "$LOG"

while is_alive "$PID_CHAIN1"; do
    echo "[$(ts)] waiting for chain1 (Exp 20)..." >> "$LOG"
    sleep 120
done

echo "[$(ts)] Chain1 done. Sleeping 30s for results to settle." >> "$LOG"
sleep 30

echo "[$(ts)] === Running Exp 21 (speed-aug control) ===" >> "$LOG"
"$PROJ/.venv/bin/python" "$PROJ/experiments/21_speed_aug_control.py" >> "$LOG" 2>&1
echo "[$(ts)] Exp 21 exit=$?" >> "$LOG"

{
echo "============================================================"
echo "[$(ts)] === Exp 21 chain complete ==="
echo "============================================================"
} >> "$LOG"
