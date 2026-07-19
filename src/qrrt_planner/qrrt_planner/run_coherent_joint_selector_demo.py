"""Standalone demo for coherent joint-data loading and score arithmetic."""

from __future__ import annotations

import argparse
import time

import numpy as np

from qrrt_planner.coherent_joint_score_selector import (
    build_coherent_joint_score_circuit,
    coherent_joint_select_grid_candidate,
    coherent_squared_distance_cost,
)


def _build_candidates(count: int, seed: int, radius: int) -> tuple:
    if count < 2:
        raise ValueError("candidate count must be at least two")
    if count > (2 * radius + 1) ** 6 - 1:
        raise ValueError("candidate count exceeds the local neighborhood")

    rng = np.random.default_rng(seed)
    near = np.full(6, 24, dtype=int)
    target = np.array([40, 35, 30, 20, 10, 5], dtype=int)
    goal = np.array([8, 12, 40, 30, 20, 38], dtype=int)

    candidates: list[tuple[int, ...]] = []
    seen = {tuple(int(x) for x in near)}
    while len(candidates) < count:
        offset = rng.integers(-radius, radius + 1, size=6)
        candidate = tuple(int(x) for x in np.clip(near + offset, 0, 48))
        if candidate in seen:
            continue
        seen.add(candidate)
        candidates.append(candidate)

    return tuple(near), tuple(target), tuple(goal), candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, choices=[4, 16, 64], default=4)
    parser.add_argument("--bins-per-joint", type=int, default=49)
    parser.add_argument("--candidate-radius", type=int, default=4)
    parser.add_argument("--grover-iters", type=int, default=1)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--best-rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--simulator-method", type=str, default="matrix_product_state")
    parser.add_argument("--optimization-level", type=int, choices=[0, 1, 2, 3], default=0)
    parser.add_argument(
        "--quantization-shift-bits",
        type=int,
        default=0,
        help="Must be zero for the full reversible-arithmetic selector.",
    )
    parser.add_argument("--mps-threads", type=int, default=1)
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build and report the circuit without executing Aer.",
    )
    args = parser.parse_args()

    if args.bins_per_joint != 49:
        raise ValueError(
            "This demonstration is defined for the requested 49-bin grid. "
            "Use --bins-per-joint 49."
        )

    near, target, goal, candidates = _build_candidates(
        args.candidates,
        args.seed,
        args.candidate_radius,
    )
    costs = [coherent_squared_distance_cost(c, target, goal) for c in candidates]
    # Choose an incumbent with roughly one quarter of candidates better so
    # one Grover iteration has a visible amplification effect.
    sorted_positions = np.argsort(costs)
    incumbent_rank = max(1, len(costs) // 4)
    incumbent_position = int(sorted_positions[incumbent_rank])

    circuit, metadata = build_coherent_joint_score_circuit(
        candidates=candidates,
        near_idx=near,
        target_idx=target,
        goal_idx=goal,
        incumbent_position=incumbent_position,
        n_iters=args.grover_iters,
        candidate_radius=args.candidate_radius,
        target_weight=1,
        goal_weight=1,
        quantization_shift_bits=args.quantization_shift_bits,
    )

    print("Coherent joint-score selector demo")
    print(f"bins per joint:          {args.bins_per_joint}")
    print(f"candidate count:         {len(candidates)}")
    print(f"candidate radius:        {args.candidate_radius}")
    print(f"incumbent position:      {incumbent_position}")
    print(f"incumbent cost:          {costs[incumbent_position]}")
    print(f"classical improving set: {sum(c < costs[incumbent_position] for c in costs)}")
    print(f"circuit qubits:          {circuit.num_qubits}")
    print(f"logical depth:           {circuit.depth()}")
    print(f"index bits:              {metadata['index_bits']}")
    print(f"joint-value bits:        {metadata['joint_value_bits']}")
    print(f"difference bits:         {metadata['difference_bits']}")
    print(f"square bits:             {metadata['square_bits']}")
    print(f"cost bits:               {metadata['cost_bits']}")
    print(f"quantization shift:      {metadata['quantization_shift_bits']}")

    if args.build_only:
        print("build-only requested; Aer execution skipped")
        return

    start = time.perf_counter()
    result = coherent_joint_select_grid_candidate(
        candidates=candidates,
        near_idx=near,
        target_idx=target,
        goal_idx=goal,
        rng=np.random.default_rng(args.seed + 1),
        n_iters=args.grover_iters,
        shots=args.shots,
        target_weight=1,
        goal_weight=1,
        best_rounds=args.best_rounds,
        score_margin=0.0,
        max_candidates=args.candidates,
        candidate_radius=args.candidate_radius,
        quantization_shift_bits=args.quantization_shift_bits,
        simulator_method=args.simulator_method,
        optimization_level=args.optimization_level,
        mps_threads=args.mps_threads,
        initial_incumbent_position=incumbent_position,
    )
    elapsed = time.perf_counter() - start

    print("selection result:")
    print(f"  selected position:     {result.candidate_position}")
    print(f"  selected cost:         {-result.selected_score:.0f}")
    print(f"  improved:              {result.improved}")
    print(f"  Grover rounds:         {result.grover_rounds}")
    print(f"  max circuit qubits:    {result.circuit_qubits_max}")
    print(f"  transpiled depth sum:  {result.transpiled_depth_total}")
    print(f"  usable shots:          {result.usable_shots_total}")
    print(f"  padding shots:         {result.padding_shots_total}")
    print(f"  elapsed seconds:       {elapsed:.3f}")


if __name__ == "__main__":
    main()
