"""
Standalone demonstration of the coherent score-table Grover selector.

This program does not require ROS 2 or MoveIt. It creates a small six-joint
candidate database, evaluates the same local extension score used by qRRT, and
runs the coherent score-table selector.
"""

from __future__ import annotations

import argparse

import numpy as np

from qrrt_planner.coherent_quantum_selector import coherent_select_grid_candidate
from qrrt_planner.grid_quantum_sampler import candidate_extension_score


def _build_demo_candidates(n_candidates: int, seed: int):
    """Create unique local six-joint candidates around a fixed near state."""
    if n_candidates < 2:
        raise ValueError("n_candidates must be at least 2")
    if n_candidates > 64:
        raise ValueError("demo supports at most 64 candidates")

    rng = np.random.default_rng(seed)
    near = np.array([36, 36, 36, 36, 36, 36], dtype=int)
    target = np.array([24, 48, 55, 42, 28, 50], dtype=int)
    goal = np.array([20, 50, 58, 45, 25, 52], dtype=int)

    candidates = []
    seen = set()
    while len(candidates) < n_candidates:
        offset = tuple(int(x) for x in rng.integers(-4, 5, size=6))
        if offset == (0, 0, 0, 0, 0, 0):
            continue
        candidate = tuple(int(near[j] + offset[j]) for j in range(6))
        if candidate in seen:
            continue
        seen.add(candidate)
        candidates.append(candidate)

    return tuple(int(x) for x in near), tuple(int(x) for x in target), tuple(int(x) for x in goal), candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--grover-iters", type=int, default=1)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--best-rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--simulator-method", type=str, default="matrix_product_state")
    parser.add_argument("--optimization-level", type=int, choices=[0, 1, 2, 3], default=0)
    args = parser.parse_args()

    near, target, goal, candidates = _build_demo_candidates(args.candidates, args.seed)

    scores = [
        candidate_extension_score(
            candidate_idx=candidate,
            near_idx=near,
            target_idx=target,
            goal_idx=goal,
        )
        for candidate in candidates
    ]

    print("Coherent score-table selector demo")
    print(f"candidate count:         {len(candidates)}")
    print(f"near index:              {near}")
    print(f"target index:            {target}")
    print(f"goal index:              {goal}")
    print("candidate scores:")
    for i, (candidate, score) in enumerate(zip(candidates, scores)):
        print(f"  {i:2d}: score={score: .6f} candidate={candidate}")

    rng = np.random.default_rng(args.seed + 1)
    result = coherent_select_grid_candidate(
        candidates=candidates,
        near_idx=near,
        target_idx=target,
        goal_idx=goal,
        rng=rng,
        n_iters=args.grover_iters,
        shots=args.shots,
        best_rounds=args.best_rounds,
        score_margin=0.0,
        max_candidates=args.candidates,
        simulator_method=args.simulator_method,
        optimization_level=args.optimization_level,
    )

    print("selection result:")
    print(f"  initial position:      {result.initial_position}")
    print(f"  initial score:         {result.initial_score:.6f}")
    print(f"  selected position:     {result.candidate_position}")
    print(f"  selected score:        {result.selected_score:.6f}")
    print(f"  improved:              {result.improved}")
    print(f"  Grover rounds:         {result.grover_rounds}")
    print(f"  marked count total:    {result.marked_count_total}")
    print(f"  max circuit qubits:    {result.circuit_qubits_max}")
    print(f"  transpiled depth sum:  {result.transpiled_depth_total}")
    print(f"  usable shots:          {result.usable_shots_total}")
    print(f"  padding shots:         {result.padding_shots_total}")
    print(f"  nonimproving proposals:{result.nonimproving_proposals}")


if __name__ == "__main__":
    main()
