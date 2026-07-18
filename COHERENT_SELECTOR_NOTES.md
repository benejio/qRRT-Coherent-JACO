# Experimental Coherent Score-Table Selector

## What changed

A new selector mode, `coherent-score-table`, has been added to the qRRT planner.

The original selector does this:

1. Python computes every candidate score.
2. Python builds the list of improving candidate indices.
3. The Grover oracle phase-marks that supplied list.

The new selector does this:

1. Python computes every candidate score.
2. Candidate scores are converted into order-preserving integer ranks.
3. The circuit coherently loads the score rank associated with each candidate index.
4. A reversible comparator checks whether the score rank beats the incumbent threshold.
5. The comparison result phase-marks improving states.
6. The score lookup and comparator are uncomputed.
7. Grover diffusion is applied to the candidate-index register.
8. The candidate index is measured.

No classical improving-index list is passed to the new circuit.

## Scientific scope

This is a coherent marked-set-construction prototype, but it is not yet the full coordinate-arithmetic selector described as future work in the thesis.

- Candidate generation remains classical.
- MoveIt state and edge collision checking remain classical.
- Python still computes the floating-point extension scores.
- The circuit performs score lookup, incumbent comparison, phase marking, diffusion, and measurement coherently.

The explicit QROM lookup uses a number of controlled gates that grows with candidate count. It therefore demonstrates coherent oracle behavior but does not establish end-to-end quantum query advantage.

## Files added

- `src/qrrt_planner/qrrt_planner/coherent_quantum_selector.py`
- `src/qrrt_planner/qrrt_planner/run_coherent_selector_demo.py`
- `tests/test_coherent_quantum_selector.py`

## Files updated

- `src/qrrt_planner/qrrt_planner/grid_quantum_sampler.py`
- `src/qrrt_planner/qrrt_planner/qrrt_grid.py`
- `src/qrrt_planner/qrrt_planner/run_qrrt_grid.py`
- `src/qrrt_planner/setup.py`
- `README.md`

## Standalone test

After rebuilding the workspace:

```bash
source /opt/ros/humble/setup.bash
cd ~/ws_3dof
colcon build --symlink-install
source install/setup.bash

ros2 run qrrt_planner run_coherent_selector_demo \
  --candidates 8 \
  --grover-iters 1 \
  --shots 1024 \
  --best-rounds 3 \
  --seed 4
```

## JACO planner test

Start MoveIt and add a planning scene as usual. Then begin with a small candidate count:

```bash
ros2 run qrrt_planner run_qrrt_grid \
  --quantum-selector coherent-score-table \
  --quantum-candidates 8 \
  --coherent-max-candidates 8 \
  --quantum-iters 1 \
  --quantum-shots 128 \
  --quantum-best-rounds 3 \
  --goal-radius-idx 3 \
  --q-start "0.0,3.1416,3.1416,0.0,0.0,0.0" \
  --q-goal "-1.431,4.189,5.009,2.251,-2.461,-1.536"
```

Increase to 16 or 32 candidates only after checking circuit depth and simulation time. The default safety limit is 64 candidates. The planner raises an error rather than silently truncating the candidate database.

## Tests performed

The included tests verify:

- exact order-preserving score-rank encoding;
- amplification of one improving state among four candidates;
- coherent selector integration without a marked-index input;
- enforcement of the candidate safety limit;
- a complete small-grid qRRT smoke test using the coherent selector.
