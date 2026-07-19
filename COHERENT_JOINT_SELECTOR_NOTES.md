# Coherent joint-data selector

This repository now includes an experimental selector named:

```text
coherent-joint-score
```

It implements the requested sequence:

```text
coherent joint-data loading
-> quantum score arithmetic
-> quantum comparison
-> Grover diffusion and measurement
```

## What is coherent

For each Grover round, the circuit:

1. Places the candidate-index register in uniform superposition.
2. Coherently loads each of the six integer joint-grid indices from the candidate table.
3. Reversibly subtracts each target and goal joint index.
4. Squares each signed difference with a reversible quantum multiplier.
5. Applies the integer weights and accumulates the results in a quantum cost register.
6. Reversibly compares the candidate cost with the incumbent cost.
7. Phase-marks candidates whose cost is lower than the incumbent cost.
8. Uncomputes the comparison, arithmetic, and joint-data registers.
9. Applies Grover diffusion and measures a candidate index.

No candidate score table, partial-cost table, or classical improving-index list
is supplied to the quantum circuit. The only QROM maps each candidate index to
the candidate's joint-grid indices.

## Score used by this selector

The original planner score contains Euclidean norms and therefore square roots.
The coherent selector uses the quantum-friendly integer surrogate

```text
cost(c) = wr * ||c - q_rand||^2 + wg * ||c - q_goal||^2
```

Lower cost is better. The matched classical selector can use the same score with

```bash
--score-mode squared-distance
```

This preserves the same target-plus-goal intent but is not numerically identical
to the original Euclidean progress score.

## Joint and arithmetic registers

With 49 bins, each joint-grid index is in 0 through 48 and requires six qubits.
All six candidate joint indices are loaded coherently and processed sequentially
through a shared joint register. Each arithmetic pass also uses a sign-capable
difference register, a double-width square register, and the shared cost register.
The sequential layout keeps the complete 49-bin JACO circuit within Aer's
63-qubit MPS limit while subtraction and squaring still happen inside the circuit
instead of being replaced by classically generated contribution lookups.

## Candidate counts

The intended candidate counts are:

```text
4 16 64
```

Four and sixteen candidates are suitable for direct development tests. A
64-candidate circuit builds successfully, but exact gate-level MPS simulation is
substantially slower because the explicit reversible QROM grows with candidate
count and is used repeatedly inside the planner.

## Standalone tests

```bash
ros2 run qrrt_planner run_coherent_joint_selector_demo \
  --candidates 4 \
  --bins-per-joint 49 \
  --grover-iters 1 \
  --shots 128 \
  --best-rounds 1
```

Then try 16:

```bash
ros2 run qrrt_planner run_coherent_joint_selector_demo \
  --candidates 16 \
  --bins-per-joint 49 \
  --grover-iters 1 \
  --shots 128 \
  --best-rounds 1
```

For 64 candidates, build the circuit first without executing it:

```bash
ros2 run qrrt_planner run_coherent_joint_selector_demo \
  --candidates 64 \
  --bins-per-joint 49 \
  --build-only
```

Remove `--build-only` to attempt full MPS execution. Use an external timeout.

## Full JACO planner

```bash
ros2 run qrrt_planner run_qrrt_grid \
  --bins-per-joint 49 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536" \
  --max-iters 10000 \
  --goal-radius-idx 3 \
  --quantum-candidates 4 \
  --quantum-candidate-radius 4 \
  --quantum-iters 1 \
  --quantum-shots 128 \
  --quantum-best-rounds 3 \
  --quantum-score-margin 0 \
  --quantum-selector coherent-joint-score \
  --coherent-max-candidates 64 \
  --coherent-simulator-method matrix_product_state
```

Start with four candidates. Increase to 16 after the first complete planner run.
Treat 64 as a resource experiment until runtime is measured on the target
workstation.

## Matched classical comparison

```bash
ros2 run qrrt_planner run_crrt_grid \
  --bins-per-joint 49 \
  --q-start="0.0,3.142,3.142,0.0,0.0,0.0" \
  --q-goal="-1.431,4.189,5.009,2.251,-2.461,-1.536" \
  --candidate-count 4 \
  --candidate-radius 4 \
  --target-weight 1 \
  --goal-weight 1 \
  --best-rounds 3 \
  --score-margin 0 \
  --score-mode squared-distance
```

## Scope

MoveIt candidate generation, state collision checking, and edge checking remain
classical. The new contribution is coherent candidate-score evaluation and
comparison over the already collision-filtered candidate set. A quantum
collision oracle remains separate future work.
