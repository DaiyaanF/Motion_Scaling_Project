#!/usr/bin/env bash
# Pilot study protocol for one participant (practice is run separately, see below):
#   fixed      10 segments, fixed 1.0x
#   step       10 segments, step 0.5x / 2.0x (alternating per segment)
#   quadratic  10 segments, quadratic ramp 0.5x <-> 2.0x
#
# Each run is a separate collector session (its own bag), tagged with
# --trial-label so batch_summary.py can tell the conditions apart.
#
# Usage:
#   ./run_protocol.sh P01                      # protocol order
#   ./run_protocol.sh P01 --shuffle            # randomize the order of the 3 measured runs
#   ./run_protocol.sh P01 --same-path 7        # the 3 measured runs use one path (seed 7)
#   ./run_protocol.sh P01 -- --show-detection  # anything after -- goes to every collector run
#
# Practice (run separately, before this script; not used in the analysis):
#   python bezier_collector.py --participant P01 --trial-label practice --segments 4 --fixed 1.0
#
# Needs the dVRK, AMBF and the teleop already running (see the project guide).

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <participant_id> [--shuffle] [--same-path SEED] [-- extra collector args]" >&2
    exit 1
fi
PARTICIPANT="$1"; shift
SHUFFLE=0
SEED_ARGS=()
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --shuffle) SHUFFLE=1; shift ;;
        --same-path) SEED_ARGS=(--seed "$2"); shift 2 ;;
        --) shift; EXTRA=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

cd "$(dirname "$0")"

run() {  # label, then collector args
    local label="$1"; shift
    echo
    echo "=== ${PARTICIPANT}: ${label} ==="
    read -r -p "Press Enter to start (Ctrl+C to stop the protocol)... "
    python bezier_collector.py --participant "$PARTICIPANT" --trial-label "$label" "$@" "${EXTRA[@]}"
}

MEASURED=(fixed step quadratic)
if [[ $SHUFFLE -eq 1 ]]; then
    mapfile -t MEASURED < <(printf '%s\n' "${MEASURED[@]}" | shuf)
fi
echo "Participant ${PARTICIPANT}: ${MEASURED[*]}"

for condition in "${MEASURED[@]}"; do
    case "$condition" in
        fixed)     run fixed     --segments 10 --fixed "1.0"         "${SEED_ARGS[@]}" ;;
        step)      run step      --segments 10 --step "0.5,2.0"      "${SEED_ARGS[@]}" ;;
        quadratic) run quadratic --segments 10 --quadratic "0.5,2.0" "${SEED_ARGS[@]}" ;;
    esac
done

echo
echo "Done. Summarize with: python batch_summary.py --participants ${PARTICIPANT}"
