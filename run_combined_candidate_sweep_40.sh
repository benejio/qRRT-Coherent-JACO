#!/usr/bin/env bash
set -eo pipefail

# Combined classical/qRRT candidate-count sweep.
# Default behavior:
#   - Scene 1 only
#   - k_c in {64, 128, 256, 512}
#   - seeds 1..40
#
# Optional examples:
#   SCENES="1 2" ./run_combined_candidate_sweep_40.sh
#   N_SEEDS=10 ./run_combined_candidate_sweep_40.sh
#   K_VALUES="64 512" ./run_combined_candidate_sweep_40.sh

cd ~/ws_3dof
source /opt/ros/humble/setup.bash
source install/setup.bash

SCENES="${SCENES:-1}"
K_VALUES="${K_VALUES:-64 128 256 512}"
N_SEEDS="${N_SEEDS:-40}"
BINS_PER_JOINT="${BINS_PER_JOINT:-73}"
CANDIDATE_RADIUS="${CANDIDATE_RADIUS:-4}"
MAX_ITERS="${MAX_ITERS:-10000}"
GOAL_RADIUS_IDX="${GOAL_RADIUS_IDX:-3}"
OUTDIR="${OUTDIR:-$HOME/ws_3dof/results/postselect_rngsplit_combined_candidate_sweep_40_bins${BINS_PER_JOINT}}"
mkdir -p "$OUTDIR"
RUN_TIMEOUT="${RUN_TIMEOUT:-30m}"

seed_done () {
  local file="$1"
  local seed="$2"

  [ -f "$file" ] || return 1

  python3 - "$file" "$seed" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
seed = int(sys.argv[2])

try:
    df = pd.read_csv(path)
except Exception:
    sys.exit(1)

if "seed" not in df.columns:
    sys.exit(1)

done = set(df["seed"].dropna().astype(int))
sys.exit(0 if seed in done else 1)
PY
}

check_moveit () {
  if ! ros2 service list | grep -q '^/check_state_validity$'; then
    echo "ERROR: /check_state_validity is not available. Start MoveIt/RViz first:"
    echo "  ros2 launch jaco_moveit_config demo.launch.py"
    exit 1
  fi
}

clear_obstacles () {
  ros2 run qrrt_planner add_box_obstacle --remove --id box1 || true
  ros2 run qrrt_planner add_box_obstacle --remove --id cylinder1 || true
  ros2 run qrrt_planner add_box_obstacle --remove --id sphere1 || true
}

add_scene1_obstacles () {
  clear_obstacles

  ros2 run qrrt_planner add_box_obstacle \
    --id box1 \
    --shape box \
    --x 0.25 --y 0.00 --z 0.38 \
    --sx 0.30 --sy 0.95 --sz 0.10

  ros2 run qrrt_planner add_box_obstacle \
    --id cylinder1 \
    --shape cylinder \
    --x 0.25 --y 0.22 --z 0.58 \
    --sx 0.07 --sz 0.30

  ros2 run qrrt_planner add_box_obstacle \
    --id sphere1 \
    --shape sphere \
    --x 0.25 --y -0.22 --z 0.52 \
    --sx 0.09

  sleep 1
}

add_scene2_obstacles () {
  clear_obstacles

  ros2 run qrrt_planner add_box_obstacle \
    --id box1 \
    --shape box \
    --x 0.25 --y 0.00 --z 0.38 \
    --sx 0.30 --sy 0.95 --sz 0.10

  ros2 run qrrt_planner add_box_obstacle \
    --id cylinder1 \
    --shape cylinder \
    --x 0.25 --y 0.00 --z 0.58 \
    --sx 0.07 --sz 0.30

  ros2 run qrrt_planner add_box_obstacle \
    --id sphere1 \
    --shape sphere \
    --x 0.25 --y 0.25 --z 0.52 \
    --sx 0.09

  sleep 1
}

configure_scene () {
  local scene="$1"

  case "$scene" in
    1)
      Q_START="0.0,3.142,3.142,0.0,0.0,0.0"
      Q_GOAL="-1.431,4.189,5.009,2.251,-2.461,-1.536"
      add_scene1_obstacles
      ;;
    2)
      Q_START="-2.094,3.194,1.693,-1.274,1.117,2.356"
      Q_GOAL="-1.658,3.142,4.660,2.042,-2.374,-2.356"
      add_scene2_obstacles
      ;;
    *)
      echo "ERROR: unknown scene '$scene'. Use SCENES=\"1\", SCENES=\"2\", or SCENES=\"1 2\"."
      exit 1
      ;;
  esac
}

run_classical () {
  local scene="$1"
  local kc="$2"
  local out_file="$3"

  echo "Running classical Scene ${scene}, kc=${kc}, seeds 1..${N_SEEDS}"

  for seed in $(seq 1 "$N_SEEDS"); do
    if seed_done "$out_file" "$seed"; then
      echo "  Classical Scene ${scene} kc=${kc} seed=${seed} already complete; skipping"
      continue
    fi

    echo "  Classical Scene ${scene} | kc=${kc} | seed=${seed}"

    if ! timeout "$RUN_TIMEOUT" ros2 run qrrt_planner run_crrt_grid \
      --bins-per-joint "$BINS_PER_JOINT" \
      --q-start="$Q_START" \
      --q-goal="$Q_GOAL" \
      --max-iters "$MAX_ITERS" \
      --goal-radius-idx "$GOAL_RADIUS_IDX" \
      --candidate-count "$kc" \
      --candidate-radius "$CANDIDATE_RADIUS" \
      --target-weight 1.0 \
      --goal-weight 1.0 \
      --best-rounds 3 \
      --score-margin 0.0 \
      --seed "$seed" \
      --csv-out "$out_file"
    then
      echo "  TIMEOUT/ERROR: Classical Scene ${scene} kc=${kc} seed=${seed}"
      continue
    fi
  done
}

run_qrrt () {
  local scene="$1"
  local kc="$2"
  local out_file="$3"

  echo "Running qRRT Scene ${scene}, kc=${kc}, seeds 1..${N_SEEDS}"

  for seed in $(seq 1 "$N_SEEDS"); do
    if seed_done "$out_file" "$seed"; then
      echo "  qRRT Scene ${scene} kc=${kc} seed=${seed} already complete; skipping"
      continue
    fi

    echo "  qRRT Scene ${scene} | kc=${kc} | seed=${seed}"

    if ! timeout "$RUN_TIMEOUT" ros2 run qrrt_planner run_qrrt_grid \
      --bins-per-joint "$BINS_PER_JOINT" \
      --q-start="$Q_START" \
      --q-goal="$Q_GOAL" \
      --max-iters "$MAX_ITERS" \
      --goal-radius-idx "$GOAL_RADIUS_IDX" \
      --quantum-candidates "$kc" \
      --quantum-candidate-radius "$CANDIDATE_RADIUS" \
      --quantum-iters 1 \
      --quantum-shots 128 \
      --quantum-best-rounds 3 \
      --quantum-target-weight 1.0 \
      --quantum-goal-weight 1.0 \
      --quantum-score-margin 0.0 \
      --seed "$seed" \
      --csv-out "$out_file"
    then
      echo "  TIMEOUT/ERROR: qRRT Scene ${scene} kc=${kc} seed=${seed}"
      continue
    fi
  done
}

check_moveit

echo "Output directory: $OUTDIR"
echo "Scenes:           $SCENES"
echo "Candidate counts: $K_VALUES"
echo "Bins per joint:   $BINS_PER_JOINT"
echo "Candidate radius: $CANDIDATE_RADIUS"
echo "Max iterations:   $MAX_ITERS"
echo "Goal radius idx:  $GOAL_RADIUS_IDX"
echo "Seeds:            1..$N_SEEDS"
echo "Candidate radius: $CANDIDATE_RADIUS"
echo "Run timeout:      $RUN_TIMEOUT"
echo "Seeds:            1..$N_SEEDS"
echo

for scene in $SCENES; do
  echo "============================================================"
  echo "Configuring Scene ${scene}"
  echo "============================================================"
  configure_scene "$scene"

  for kc in $K_VALUES; do
    CRRT_OUT="$OUTDIR/crrt_scene${scene}_kc${kc}_${N_SEEDS}seed.csv"
    QRRT_OUT="$OUTDIR/qrrt_scene${scene}_kc${kc}_${N_SEEDS}seed.csv"

    run_classical "$scene" "$kc" "$CRRT_OUT"
    run_qrrt "$scene" "$kc" "$QRRT_OUT"

    echo "Finished Scene ${scene}, kc=${kc}"
    echo "  Classical: $CRRT_OUT"
    echo "  qRRT:      $QRRT_OUT"
    echo
  done

done

echo "All requested sweeps complete."
echo "Results written to: $OUTDIR"
