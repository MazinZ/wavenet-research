#!/usr/bin/env bash
# Auto-chain: wait for Exp 17/18 to finish, then run Exp 19 and Exp 20.
# Launched 2026-04-26 while the user is asleep. Logs to results/exp_chain_log.txt.

set -u   # don't -e: continue past individual experiment failures so 20 still
         # runs even if librosa install or 19 fails.

PROJ="/home/mazin/Development/wavenet_research/wavenet_research"
cd "$PROJ"

LOG="$PROJ/results/exp_chain_log.txt"
mkdir -p "$PROJ/results"

# PID of the running experiment we wait on. Exp 17 still running but its
# slowness was blocking the chain; Exp 17's seeds 0–1 already gave a clear
# signal (90.43%, marginal vs Exp 12 fixed-ω 90.1%) so we can proceed without
# waiting for its remaining seeds. Exp 17 will continue on its own.
PID_EXP18=18818

ts() { date +'%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*" >> "$LOG"; }

is_alive() { kill -0 "$1" 2>/dev/null; }

{
echo
echo "============================================================"
echo "[$(ts)] === Exp chain starting (auto, exp18-only wait) ==="
echo "[$(ts)] PROJ=$PROJ"
echo "[$(ts)] Watching PID: exp18=$PID_EXP18 (exp17 left running independently)"
echo "============================================================"
} >> "$LOG"

# ── Phase 1: wait for both running experiments ──────────────────────────────

while is_alive "$PID_EXP18"; do
    a17=$(is_alive 18912 && echo "still running" || echo "done")
    log "waiting...  exp18=RUNNING  (exp17 status: $a17)"
    sleep 120
done

log "Exp 18 finished. Sleeping 60s for result files / CLAUDE.md to settle."
sleep 60

# ── Phase 2: install librosa for Exp 19 ─────────────────────────────────────

log "=== pip install librosa ==="
"$PROJ/.venv/bin/pip" install librosa >> "$LOG" 2>&1
LIBROSA_RC=$?
log "pip install librosa exit=$LIBROSA_RC"

# ── Phase 3: Exp 19 (time-warp invariance) ──────────────────────────────────

if [ "$LIBROSA_RC" -eq 0 ]; then
    log "=== Running Exp 19 (time-warp invariance) ==="
    "$PROJ/.venv/bin/python" "$PROJ/experiments/19_timewarp_invariance.py" >> "$LOG" 2>&1
    log "Exp 19 exit=$?"
else
    log "SKIPPING Exp 19 because librosa install failed."
fi

# ── Phase 4: Exp 20 (physical robustness — no librosa needed) ───────────────

log "=== Running Exp 20 (physical robustness) ==="
"$PROJ/.venv/bin/python" "$PROJ/experiments/20_physical_robustness.py" >> "$LOG" 2>&1
log "Exp 20 exit=$?"

# ── Done ────────────────────────────────────────────────────────────────────

{
echo "============================================================"
echo "[$(ts)] === Exp chain complete ==="
echo "============================================================"
} >> "$LOG"
