from __future__ import annotations

import numpy as np

from qrrt_planner.coherent_joint_score_selector import (
    build_coherent_joint_score_circuit,
    coherent_joint_score_weights,
    coherent_joint_select_grid_candidate,
    coherent_squared_distance_cost,
)


def test_squared_distance_cost_matches_hand_calculation():
    assert coherent_squared_distance_cost(
        candidate_idx=(1, 2),
        target_idx=(3, 2),
        goal_idx=(1, 5),
    ) == 13


def test_one_improving_candidate_is_amplified():
    # Costs to target=goal=(2,2): [16, 10, 10, 4]. Candidate 1 is the
    # incumbent, so candidate 3 is the only strictly improving state.
    candidates = [(0, 0), (1, 0), (0, 1), (1, 1)]
    result = coherent_joint_score_weights(
        candidates=candidates,
        near_idx=(0, 0),
        target_idx=(2, 2),
        goal_idx=(2, 2),
        incumbent_position=1,
        n_iters=1,
        shots=512,
        candidate_radius=1,
        simulator_method="statevector",
        seed_simulator=7,
    )
    assert result.padding_shots == 0
    assert result.probabilities[3] > 0.99


def test_circuit_uses_joint_and_cost_registers():
    candidates = [(20, 20), (21, 20), (20, 21), (21, 21)]
    circuit, metadata = build_coherent_joint_score_circuit(
        candidates=candidates,
        near_idx=(20, 20),
        target_idx=(24, 24),
        goal_idx=(24, 24),
        incumbent_position=1,
        candidate_radius=4,
    )
    names = {register.name for register in circuit.qregs}
    assert "joint_offset" in names
    assert "contribution" in names
    assert "cost" in names
    assert metadata["offset_bits"] == 4
    assert metadata["cost_bits"] >= 1


def test_selector_returns_nonworse_candidate_without_marked_list():
    candidates = [(20, 20), (21, 20), (20, 21), (21, 21)]
    result = coherent_joint_select_grid_candidate(
        candidates=candidates,
        near_idx=(20, 20),
        target_idx=(24, 24),
        goal_idx=(24, 24),
        rng=np.random.default_rng(1),
        n_iters=1,
        shots=512,
        best_rounds=1,
        candidate_radius=4,
        max_candidates=4,
        simulator_method="statevector",
    )
    assert result.selector_kind == "coherent-joint-score"
    assert result.selected_score >= result.initial_score
    assert result.circuit_qubits_max > 0


def test_64_candidate_circuit_builds_for_49_bin_grid():
    rng = np.random.default_rng(4)
    near = np.full(6, 24, dtype=int)
    candidates = []
    seen = {tuple(near)}
    while len(candidates) < 64:
        candidate = tuple(
            int(x) for x in np.clip(near + rng.integers(-4, 5, size=6), 0, 48)
        )
        if candidate in seen:
            continue
        seen.add(candidate)
        candidates.append(candidate)

    circuit, metadata = build_coherent_joint_score_circuit(
        candidates=candidates,
        near_idx=tuple(near),
        target_idx=(40, 35, 30, 20, 10, 5),
        goal_idx=(8, 12, 40, 30, 20, 38),
        incumbent_position=0,
        n_iters=1,
        candidate_radius=4,
    )
    assert metadata["index_bits"] == 6
    assert metadata["offset_bits"] == 4
    assert circuit.num_qubits > 0
