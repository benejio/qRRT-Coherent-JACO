#!/usr/bin/env bash
set -eo pipefail

# Matched classical versus coherent-joint-score JACO sweep.
# The coherent circuit is much larger than the marked-list circuit, so the
# defaults intentionally begin with one seed and candidate counts 4, 16, 64.

cd ~/ws_3dof
source /opt/ros/humble/setup.bash
source install/setup.bash

SCENES="${SCENES:-1}"
K_VALUES="${K_VALUES:-4 16 64}"
N_SEEDS="${N_SEEDS:-1}"
BINS_PER_JOINT="${BINS_PER_JOINT:-49}"
CANDIDATE_RADIUS="${CANDIDATE_RADIUS:-4}"
MAX_ITERS="${MAX_ITERS:-10000}"
GOAL_RADIUS_IDX="${GOAL_RADIUS_IDX:-3}"
QUANTUM_SHOTS="${QUANTUM_SHOTS:-128}"
BEST_ROUNDS="${BEST_ROUNDS:-3}"
QUANTIZATION_SHIFT_BITS="${QUANTIZATION_SHIFT_BITS:-0}"
MPS_THREADS="${MPS_THREADS:-1}"
RUN_TIMEOUT="${RUN_TIMEOUT:-2h}"
OUTDIR="${OUTDIR:-$HOME/ws_3dof/results/coherent_joint_bins49}"
mkdir -p "$OUTDIR"

check_moveit () {
  if ! ros2 service list | grep -q '^/check_state_validity$'; then
    echo "ERROR: Start MoveIt first:"
    echo "  ros2 launch jaco_moveit_config demo.launch.py"
    exit 1
  fi
}

clear_obstacles () {
  ros2 run qrrt_planner add_box_obstacle --remove --id box1 || true
  ros2 run qrrt_planner add_box_obstacle --remove --id cylinder1 || true
  ros2 run qrrt_planner add_box_obstacle --remove --id sphere1 || true
}

configure_scene () {
  local scene="$1"
  clear_obstacles

  case "$scene" in
    1)
      Q_START="0.0,3.142,3.142,0.0,0.0,0.0"
      Q_GOAL="-1.431,4.189,5.009,2.251,-2.461,-1.536"
      ros2 run qrrt_planner add_box_obstacle --id box1 --shape box \
        --x 0.25 --y 0.00 --z 0.38 --sx 0.30 --sy 0.95 --sz 0.10
      ros2 run qrrt_planner add_box_obstacle --id cylinder1 --shape cylinder \
        --x 0.25 --y 0.22 --z 0.58 --sx 0.07 --sz 0.30
      ros2 run qrrt_planner add_box_obstacle --id sphere1 --shape sphere \
        --x 0.25 --y -0.22 --z 0.52 --sx 0.09
      ;;
    2)
      Q_START="-2.094,3.194,1.693,-1.274,1.117,2.356"
      Q_GOAL="-1.658,3.142,4.660,2.042,-2.374,-2.356"
      ros2 run qrrt_planner add_box_obstacle --id box1 --shape box \
        --x 0.25 --y 0.00 --z 0.38 --sx 0.30 --sy 0.95 --sz 0.10
      ros2 run qrrt_planner add_box_obstacle --id cylinder1 --shape cylinder \
        --x 0.25 --y 0.00 --z 0.58 --sx 0.07 --sz 0.30
      ros2 run qrrt_planner add_box_obstacle --id sphere1 --shape sphere \
        --x 0.25 --y 0.25 --z 0.52 --sx 0.09
      ;;
    *)
      echo "Unknown scene: $scene"
      exit 1
      ;;
  esac
  sleep 1
}

check_moveit

echo "Output:             $OUTDIR"
echo "Scenes:             $SCENES"
echo "Candidates:         $K_VALUES"
echo "Bins per joint:     $BINS_PER_JOINT"
echo "Seeds:              1..$N_SEEDS"
echo "Run timeout:        $RUN_TIMEOUT"
echo

for scene in $SCENES; do
  configure_scene "$scene"

  for kc in $K_VALUES; do
    for seed in $(seq 1 "$N_SEEDS"); do
      echo "Classical | scene=$scene kc=$kc seed=$seed"
      timeout "$RUN_TIMEOUT" ros2 run qrrt_planner run_crrt_grid \
        --bins-per-joint "$BINS_PER_JOINT" \
        --q-start="$Q_START" \
        --q-goal="$Q_GOAL" \
        --max-iters "$MAX_ITERS" \
        --goal-radius-idx "$GOAL_RADIUS_IDX" \
        --candidate-count "$kc" \
        --candidate-radius "$CANDIDATE_RADIUS" \
        --target-weight 1 \
        --goal-weight 1 \
        --best-rounds "$BEST_ROUNDS" \
        --score-margin 0 \
        --score-mode squared-distance \
        --seed "$seed" \
        --csv-out "$OUTDIR/crrt_scene${scene}_kc${kc}.csv" || true

      echo "Coherent quantum | scene=$scene kc=$kc seed=$seed"
      timeout "$RUN_TIMEOUT" ros2 run qrrt_planner run_qrrt_grid \
        --bins-per-joint "$BINS_PER_JOINT" \
        --q-start="$Q_START" \
        --q-goal="$Q_GOAL" \
        --max-iters "$MAX_ITERS" \
        --goal-radius-idx "$GOAL_RADIUS_IDX" \
        --quantum-candidates "$kc" \
        --quantum-candidate-radius "$CANDIDATE_RADIUS" \
        --quantum-iters 1 \
        --quantum-shots "$QUANTUM_SHOTS" \
        --quantum-best-rounds "$BEST_ROUNDS" \
        --quantum-target-weight 1 \
        --quantum-goal-weight 1 \
        --quantum-score-margin 0 \
        --quantum-selector coherent-joint-score \
        --coherent-max-candidates 64 \
        --coherent-simulator-method matrix_product_state \
        --coherent-quantization-shift-bits "$QUANTIZATION_SHIFT_BITS" \
        --coherent-mps-threads "$MPS_THREADS" \
        --seed "$seed" \
        --csv-out "$OUTDIR/qrrt_scene${scene}_kc${kc}.csv" || true
    done
  done
done
