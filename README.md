# QRRT Planner on Discretized Joint-Space Grids

This repository contains a reproducible ROS 2 / MoveIt workspace for testing motion planning on a 6-DOF Kinova JACO arm.

The current focus is comparing:

- Matched classical grid-RRT on a discretized joint-space grid
- Grover-guided grid-RRT on the same discretized joint-space grid
- Grid-based A* on the same discretized configuration space

The planners search in a discretized 6D joint configuration space. Collision checking is performed through MoveIt using the continuous robot model and planning-scene obstacles.

Important: the Grover-guided planner uses Qiskit simulation unless IBM execution is explicitly enabled. Simulator wall-clock time should be treated as prototype runtime, not as quantum hardware runtime.

---

## Repository Layout

This repository root is intended to be the ROS 2 workspace root.

ROS packages are located in:

```text
src/
```

Included packages:

```text
src/jaco_description
src/jaco_moveit_config
src/kinova_description
src/qrrt_planner
```

This repository intentionally includes the JACO description and MoveIt configuration packages so the workspace can be cloned, built, and run without separately generating a MoveIt setup.

Generated ROS folders are excluded:

```text
build/
install/
log/
```

Experimental output folders under `results/` are also not required for building or running the planners.

---

## Main Planner Files

Main Python files under `src/qrrt_planner/qrrt_planner/`:

| File | Purpose |
|---|---|
| `moveit_collision_checker.py` | Connects to MoveIt and checks robot state validity. |
| `grid_joint_space.py` | Builds the discretized joint-space grid and provides A* search utilities. |
| `crrt_grid.py` | Matched classical RRT over the discretized joint-space grid. |
| `qrrt_grid.py` | Grover-guided RRT over the discretized joint-space grid. |
| `grid_quantum_sampler.py` | Selects candidates using the original classically marked Grover-style distribution. |
| `coherent_quantum_selector.py` | Experimental coherent score-table lookup and in-circuit incumbent comparison. |
| `oracle_qiskit.py` | Builds and runs Grover circuits using Qiskit. |
| `add_box_obstacle.py` | Adds or removes box, sphere, and cylinder obstacles in the MoveIt planning scene. |
| `run_crrt_grid.py` | Command-line runner for matched classical grid-RRT. |
| `run_qrrt_grid.py` | Command-line runner for Grover-guided grid-RRT. |
| `run_coherent_selector_demo.py` | Standalone coherent-selector demo that does not require ROS 2 or MoveIt. |
| `run_grid_astar.py` | Command-line runner for a single grid A* search. |
| `benchmark_grid_astar.py` | Repeated A* benchmark runner with CSV output. |
| `compare_pc_qc_goal_closest.py` | Diagnostic for checking that classical and quantum setup/candidate construction match. |
| `compare_pc_qc_normal_trees.py` | Diagnostic for comparing normal classical and quantum tree divergence. |

The repository root also contains:

| File | Purpose |
|---|---|
| `run_combined_candidate_sweep_40.sh` | Convenience script for running matched classical and Grover-guided candidate-count sweeps. |

---

## System Requirements

Tested environment:

```text
Ubuntu 22.04
ROS 2 Humble
MoveIt 2
Python 3.10
Qiskit / Qiskit Aer
```

---

## Clone and Build

Clone the repository into a folder named `ws_3dof`:

```bash
cd ~
git clone https://github.com/benejio/qRRT-3D-Jaco.git ws_3dof
cd ~/ws_3dof
```

Build the full workspace:

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source ~/ws_3dof/install/setup.bash
```

Check that the packages are available:

```bash
ros2 pkg list | grep -E "qrrt_planner|jaco_description|jaco_moveit_config|kinova_description"
```

---

## Python Dependencies

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

This only installs the Python/Qiskit dependencies. ROS 2 Humble and MoveIt 2 must still be installed through the normal ROS installation process.

---

## Launch MoveIt

Before running any planner, `move_group` must be running.

In one terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/ws_3dof/install/setup.bash
ros2 launch jaco_moveit_config demo.launch.py
```

You do not need to actively use RViz to run the planners, but this launch file starts the MoveIt services needed by the planners.

In another terminal, verify the state-validity service:

```bash
source /opt/ros/humble/setup.bash
source ~/ws_3dof/install/setup.bash
ros2 service list | grep check_state_validity
```

Expected output:

```text
/check_state_validity
```

The planner relies on `/check_state_validity`. Some ROS control warnings can appear in the demo launch, but the planner can still run as long as this service is available.

---

## Joint-Space Grid

The robot has 6 joints:

```text
q = [q1, q2, q3, q4, q5, q6]
```

Current joint limits:

```text
joint 1: [-pi, pi]
joint 2: [0, 2pi]
joint 3: [0, 2pi]
joint 4: [-pi, pi]
joint 5: [-pi, pi]
joint 6: [-pi, pi]
```

With:

```bash
--bins-per-joint 73
```

This corresponds to roughly 5-degree spacing over a 360-degree joint range when both endpoints are included. The full grid contains:

```text
73^6 = 151,334,226,289 possible discrete joint states
```

Each grid state represents one full robot joint configuration. MoveIt checks whether sampled states and interpolated edges are collision-free.

The Grover-guided planner does not search the full `73^6` grid at each expansion. It searches a filtered local candidate set around the nearest tree node.

---

## Add Planning-Scene Obstacles

If MoveIt is restarted, obstacles usually need to be re-added.

```bash
source /opt/ros/humble/setup.bash
source ~/ws_3dof/install/setup.bash
```

### Add Scene 1 Obstacles

Scene 1 uses a shelf obstacle, a cylinder on the `+y` side of the shelf, and a sphere on the `-y` side of the shelf.

```bash
ros2 run qrrt_planner add_box_obstacle --remove --id box1
ros2 run qrrt_planner add_box_obstacle --remove --id sphere1
ros2 run qrrt_planner add_box_obstacle --remove --id cylinder1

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
```

### Add Scene 2 Obstacles

Scene 2 uses the same shelf location, moves the cylinder to the center of the shelf, and places the sphere on the `+y` side of the cylinder.

```bash
ros2 run qrrt_planner add_box_obstacle --remove --id box1
ros2 run qrrt_planner add_box_obstacle --remove --id cylinder1
ros2 run qrrt_planner add_box_obstacle --remove --id sphere1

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
```

---

## Experiment Scenes

Only the two JACO scenes used in the current manuscript are listed here. Earlier exploratory scenes have been removed from the README to keep the repository documentation consistent with the paper.

### Scene 1

Scene 1 uses the shelf, cylinder, and sphere obstacle layout from the Scene 1 obstacle command block above.

Start radians:

```text
q_start = [0.0, 3.142, 3.142, 0.0, 0.0, 0.0]
```

Goal RViz degrees:

```text
[-82 deg, 240 deg, 287 deg, 129 deg, -141 deg, -88 deg]
```

Goal radians:

```text
q_goal = [-1.431, 4.189, 5.009, 2.251, -2.461, -1.536]
```

### Scene 2

Scene 2 keeps the shelf in the same position as Scene 1, places the cylinder at the center of the shelf, and places the spherical obstacle on the `+y` side of the cylinder. The start and goal configurations are selected on the opposite, non-ball side of the cylinder.

Obstacle layout:

```text
shelf/box: center = (0.25, 0.00, 0.38), size = (0.30, 0.95, 0.10)
cylinder:  center = (0.25, 0.00, 0.58), radius = 0.07, height = 0.30
sphere:    center = (0.25, 0.25, 0.52), radius = 0.09
```

Start RViz degrees:

```text
[-120 deg, 183 deg, 97 deg, -73 deg, 64 deg, 135 deg]
```

Start radians:

```text
q_start = [-2.094, 3.194, 1.693, -1.274, 1.117, 2.356]
```

Goal RViz degrees:

```text
[-95 deg, 180 deg, 267 deg, 117 deg, -136 deg, -135 deg]
```

Goal radians:

```text
q_goal = [-1.658, 3.142, 4.660, 2.042, -2.374, -2.356]
```

---

## Run Classical Grid-RRT

Single Scene 1 run using the matched classical selector:

```bash
ros2 run qrrt_planner run_crrt_grid \
  --bins-per-joint 73 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536" \
  --max-iters 2000 \
  --candidate-count 512 \
  --max-radius 4 \
  --best-rounds 3 \
  --target-weight 1.0 \
  --goal-weight 1.0 \
  --score-margin 0.0 \
  --seed 1
```

With CSV logging:

```bash
ros2 run qrrt_planner run_crrt_grid \
  --bins-per-joint 73 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536" \
  --max-iters 2000 \
  --candidate-count 512 \
  --max-radius 4 \
  --best-rounds 3 \
  --target-weight 1.0 \
  --goal-weight 1.0 \
  --score-margin 0.0 \
  --seed 1 \
  --csv-out ~/ws_3dof/results/crrt_test.csv \
  --debug-log ~/ws_3dof/results/crrt_test_debug.csv
```

Use `--max-radius 2` for the radius-two Scene 1/Scene 2 sweeps and `--max-radius 4` for the Scene 1 radius-four sweep.

---

## Run Grover-Guided Grid-RRT

Single Scene 1 run:

```bash
ros2 run qrrt_planner run_qrrt_grid \
  --bins-per-joint 73 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536" \
  --max-iters 2000 \
  --quantum-candidates 512 \
  --max-radius 4 \
  --quantum-iters 1 \
  --quantum-shots 128 \
  --quantum-best-rounds 3 \
  --quantum-target-weight 1.0 \
  --quantum-goal-weight 1.0 \
  --quantum-score-margin 0.0 \
  --seed 1
```

With CSV logging:

```bash
ros2 run qrrt_planner run_qrrt_grid \
  --bins-per-joint 73 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536" \
  --max-iters 2000 \
  --quantum-candidates 512 \
  --max-radius 4 \
  --quantum-iters 1 \
  --quantum-shots 128 \
  --quantum-best-rounds 3 \
  --quantum-target-weight 1.0 \
  --quantum-goal-weight 1.0 \
  --quantum-score-margin 0.0 \
  --seed 1 \
  --csv-out ~/ws_3dof/results/qrrt_test.csv \
  --debug-log ~/ws_3dof/results/qrrt_test_debug.csv
```

Important: the current quantum path uses Qiskit simulation unless `--quantum-use-ibm` is enabled. Simulator wall-clock time is prototype runtime, not real quantum hardware runtime.

---

## Run Grid A*

Single A* run:

```bash
ros2 run qrrt_planner run_grid_astar \
  --bins-per-joint 73 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536"
```

Benchmark form with CSV output:

```bash
ros2 run qrrt_planner benchmark_grid_astar \
  --bins-per-joint 73 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536" \
  --trials 1 \
  --scenario-name "scene_1" \
  --csv-out ~/ws_3dof/results/grid_astar_scene_1.csv
```

---

## Candidate Sets and Local Radius

Candidate counts used in the current sweeps:

```text
64, 128, 256, 512
```

Classical uses:

```bash
--candidate-count
```

Grover-guided qRRT uses:

```bash
--quantum-candidates
```

The requested candidate count is an upper bound, not a guarantee. Invalid states, invalid edges, candidates already present in the tree, duplicates, and local grid limits reduce the actual candidate set before it is sent to the selector.

In the 6D JACO grid, the maximum local-neighborhood size before filtering is:

| Local radius | Maximum neighboring offsets before filtering |
|---:|---:|
| 2 | 84 |
| 4 | 1288 |

This means that for `--max-radius 2`, requesting `k_c = 256` or `k_c = 512` does not create a 256- or 512-candidate local database. Those larger radius-two requests mainly act as a candidate-set saturation check.

For `--max-radius 4`, the local neighborhood is much larger, so the requested candidate counts correspond more closely to genuinely larger local candidate databases. This is the setting where Grover-style selection has more room to matter.

---

## Current qRRT Candidate-Selection Behavior

The matched classical and Grover-guided planners use the same target sampling, nearest-node search, local candidate generation, filtering, scoring rule, collision checking, edge validation, and tree-update logic. They differ only in the local candidate-selection distribution.

The current selection flow is:

1. ROS 2 / MoveIt performs state and edge checking.
2. The planner builds a valid local candidate database and removes candidates already in the tree.
3. The valid candidate list is shuffled so the database is unordered.
4. The selector starts from a random incumbent candidate.
5. Candidates are scored using progress toward the current RRT target and the final goal.
6. The improving candidates are the candidates whose score beats the incumbent by more than the score margin.
7. The matched classical selector samples uniformly from the improving set.
8. The Grover-guided selector builds a Grover-style distribution over the same improving set, samples from the shot distribution, removes padded outcomes, and returns a selected candidate.
9. The improvement search repeats for `best_rounds` or `quantum_best_rounds`.

The selected candidate is not necessarily the highest-scoring candidate. The comparison is between uniform stochastic sampling over the improving set and Grover-shaped stochastic sampling over the same improving set.

The older `top_k` / `quantum_top_k` behavior is deprecated for the current qRRT experiments. The current qRRT implementation no longer classically ranks the candidate list and marks the top-k candidates.

Common settings used in the sweeps:

```text
bins_per_joint = 10
max_iters = 2000
candidate counts = 64, 128, 256, 512
best_rounds = 3
score_margin = 0.0
target_weight = 1.0
goal_weight = 1.0
quantum_iters = 1
quantum_shots = 128
```

---

## Run Candidate Sweeps

The convenience sweep script runs matched classical and Grover-guided trials for selected scenes, seeds, and candidate counts.

Make the script executable:

```bash
chmod +x run_combined_candidate_sweep_40.sh
```

Run the radius-two Scene 1 and Scene 2 sweeps:

```bash
SCENES="1 2" \
LOCAL_RADIUS=2 \
N_SEEDS=40 \
K_VALUES="64 128 256 512" \
BINS_PER_JOINT=10 \
OUTDIR="$HOME/ws_3dof/results/radius2_scene1_scene2_40seed" \
./run_combined_candidate_sweep_40.sh
```

Run the radius-four Scene 1 sweep:

```bash
SCENES="1" \
LOCAL_RADIUS=4 \
N_SEEDS=40 \
K_VALUES="64 128 256 512" \
BINS_PER_JOINT=10 \
OUTDIR="$HOME/ws_3dof/results/radius4_full_sweep_scene1_40seed" \
./run_combined_candidate_sweep_40.sh
```

The script writes one CSV per planner, scene, and candidate count. Do not commit large raw result folders unless you intentionally want to archive experimental outputs in Git.

---

## Results Summary

Completed experiment CSVs are stored in:

```text
results/
```

The results folder includes its own README:

```text
results/README.md
```

High-level current takeaways:

- A* works, but becomes slow in harder 6D grid scenes.
- The radius-two Scene 1 and Scene 2 sweeps show candidate-set saturation: increasing `k_c` beyond 128 often does not increase the usable local candidate database.
- In the radius-two sweeps, the matched classical and Grover-guided selectors produce comparable local-improvement behavior, but Grover-guided selection does not show a consistent planner-level advantage.
- The Scene 1 radius-four sweep creates a larger local search problem. In that setting, Grover-guided grid-RRT achieves higher success at three of four candidate counts.
- The clearest positive radius-four case is `k_c = 256`, where Grover-guided grid-RRT solves 37/40 trials compared with 34/40 for the matched classical selector and also has lower median censored iterations.
- These results do not prove quantum hardware speedup. They show that Grover-guided selection can change planner behavior and can be more useful when the local candidate database is larger, but the current implementation still uses Qiskit simulation and classical candidate construction, scoring, collision checking, and post-processing.

---

## Output Metrics

The runner scripts report metrics such as:

```text
success
time_sec
iterations
nodes
classical_calls / quantum_calls
successful_extensions
invalid_random_targets
empty_candidate_sets
goal_sample_hits
duplicate_rejections
invalid_chosen_state_rejections
invalid_chosen_edge_rejections
avg_candidate_count
path_waypoints
max_radius
```

Selector-specific metrics may include:

```text
avg_marked_set_size
grover_rounds_total
grover_improvements
avg_initial_score
avg_selected_score
quantum_candidates
quantum_iters
quantum_shots
quantum_best_rounds
quantum_target_weight
quantum_goal_weight
```

Older CSVs may still contain fields from earlier top-k experiments, such as `avg_selected_rank`. Those fields are not the primary metric for the current matched-selector qRRT experiments.

---

## Current JACO Scene Sweeps

The current JACO experiments are Scene 1 and Scene 2. Scene 1 uses the shelf with the cylinder and sphere on opposite sides. Scene 2 keeps the shelf fixed, centers the cylinder, and places the sphere on the `+y` side of the cylinder.

Current sweep settings:

```text
scenes = 1, 2
candidate counts = 64, 128, 256, 512
matched random seeds = 40
radius-two sweeps = Scene 1 and Scene 2
radius-four sweep = Scene 1
```

Recommended output folder names are:

```text
results/radius2_scene1_scene2_40seed/
results/radius4_full_sweep_scene1_40seed/
```

---

## Known Issues

- The quantum runner currently prints many `Built Grover circuit with ... qubits` messages.
- A valid continuous goal may snap to a different discrete grid cell.
- The planners depend on MoveIt being active.
- Restarting MoveIt usually clears the planning scene, so obstacles may need to be re-added.
- Simulator wall-clock time should not be interpreted as quantum hardware runtime.
- Current qRRT results are simulator-based planner evidence, not proof of quantum speedup.

---

## Recommended Workflow

1. Clone the repository as `~/ws_3dof`.
2. Build and source the workspace.
3. Launch MoveIt.
4. Add the obstacle scene.
5. Run one classical and one Grover-guided sanity check.
6. Run candidate sweeps with `run_combined_candidate_sweep_40.sh`.
7. Save outputs to CSV.
8. Compare success, runtime, iterations, nodes, candidate counts, path waypoints, and selected-candidate score behavior.

---

## Notes

This repository is an experimental research codebase. The purpose is to evaluate discretized configuration-space planning and Grover-guided local sampling strategies for robotic motion planning on a 6-DOF manipulator.

---

## Experimental Coherent Score-Table Selector

The repository now includes an experimental selector that constructs the
improving predicate inside the quantum circuit instead of passing a classical
list of improving indices. It coherently loads an order-preserving score rank
for each candidate index, compares that score with the incumbent threshold,
phase-marks improving candidates, uncomputes the work registers, and applies
Grover diffusion.

This is an intermediate coherent selector:

- Candidate generation and MoveIt collision filtering remain classical.
- Python still evaluates the floating-point candidate scores.
- The circuit receives a quantum-accessible score table and performs the
  threshold comparison coherently.
- No classical marked-index list is passed to the circuit.
- The explicit QROM has O(N) gate-construction cost, so this code demonstrates
  coherent oracle semantics but does not establish end-to-end query advantage.

Run the standalone demonstration without ROS 2:

```bash
cd ~/ws_3dof
source install/setup.bash
ros2 run qrrt_planner run_coherent_selector_demo \
  --candidates 8 \
  --grover-iters 1 \
  --shots 1024 \
  --best-rounds 3 \
  --seed 4
```

Run the JACO planner with the coherent selector:

```bash
ros2 run qrrt_planner run_qrrt_grid \
  --quantum-selector coherent-score-table \
  --quantum-candidates 32 \
  --coherent-max-candidates 32 \
  --quantum-iters 1 \
  --quantum-shots 128 \
  --q-start "0.0,3.1416,3.1416,0.0,0.0,0.0" \
  --q-goal "-1.431,4.189,5.009,2.251,-2.461,-1.536"
```

Start with 8, 16, or 32 candidates. The explicit QROM circuit grows quickly.
The default safety limit is 64 candidates, and the planner raises an error
rather than silently changing the requested candidate set.

## Experimental coherent joint-data selector

A new Aer-only selector is available:

```bash
--quantum-selector coherent-joint-score
```

This selector coherently loads every candidate's integer joint-grid indices, one
joint at a time through a shared register. It then performs reversible
subtraction, signed-difference squaring, weighting, and
cost accumulation inside the circuit. It compares the computed cost with the
incumbent threshold, phase-marks lower-cost candidates, uncomputes all joint and
arithmetic work registers, and applies Grover diffusion. It does not receive a
classical candidate-score table, partial-cost table, or improving-index list.

The only QROM table maps a candidate index to the joint-grid indices of the
already collision-filtered candidate. Candidate generation and MoveIt state and
edge collision checking remain classical.

The coherent score is

```text
cost(c) = wr * ||c - q_rand||^2 + wg * ||c - q_goal||^2
```

so lower is better. For a matched classical comparison, use:

```bash
--score-mode squared-distance
```

The first planned sweep uses 49 bins per joint and candidate counts 4, 16, and 64.
See `COHERENT_JOINT_SELECTOR_NOTES.md` and
`run_coherent_joint_candidate_sweep.sh` for commands and resource cautions.
