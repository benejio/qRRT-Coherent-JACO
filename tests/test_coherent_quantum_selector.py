from __future__ import annotations

import numpy as np

from qrrt_planner.coherent_quantum_selector import (
    _score_rank_table,
    coherent_score_table_weights,
    coherent_select_grid_candidate,
)


def test_score_rank_table_preserves_order_and_ties():
    unique, ranks = _score_rank_table([2.0, -1.0, 2.0, 0.5])
    assert unique == [-1.0, 0.5, 2.0]
    assert ranks == [2, 0, 2, 1]


def test_one_marked_state_is_amplified_for_four_candidates():
    result = coherent_score_table_weights(
        scores=[0.0, 0.0, 0.0, 1.0],
        incumbent_score=0.0,
        score_margin=0.0,
        n_iters=1,
        shots=1024,
        seed_simulator=9,
        simulator_method="statevector",
    )
    assert result is not None
    assert result.padding_shots == 0
    assert result.probabilities[3] > 0.99


def test_selector_improves_without_marked_index_input():
    candidates = [(0,), (1,), (2,), (3,)]
    near = (0,)
    target = (3,)
    goal = (3,)

    # Seed 1 chooses position 1 as the initial incumbent for NumPy's current
    # Generator implementation, leaving two improving candidates. Use two
    # rounds so the selector has a chance to advance again.
    result = coherent_select_grid_candidate(
        candidates=candidates,
        near_idx=near,
        target_idx=target,
        goal_idx=goal,
        rng=np.random.default_rng(1),
        n_iters=1,
        shots=2048,
        best_rounds=2,
        score_margin=0.0,
        max_candidates=4,
        simulator_method="statevector",
    )

    assert result.selector_kind == "coherent-score-table"
    assert result.selected_score >= result.initial_score
    assert result.circuit_qubits_max > 0
    assert result.usable_shots_total > 0


def test_candidate_limit_is_enforced():
    candidates = [(i,) for i in range(5)]
    try:
        coherent_select_grid_candidate(
            candidates=candidates,
            near_idx=(0,),
            target_idx=(4,),
            goal_idx=(4,),
            rng=np.random.default_rng(0),
            max_candidates=4,
        )
    except ValueError as exc:
        assert "exceeding the configured limit" in str(exc)
    else:
        raise AssertionError("expected coherent candidate limit error")


def test_qrrt_integration_smoke_with_coherent_selector():
    from qrrt_planner.qrrt_grid import qrrt_grid

    bins = [np.linspace(0.0, 4.0, 5), np.linspace(0.0, 4.0, 5)]
    path, stats = qrrt_grid(
        q_start=[0.0, 0.0],
        q_goal=[4.0, 4.0],
        bins=bins,
        state_valid_fn=lambda q: True,
        max_iters=100,
        goal_sample_rate=0.20,
        goal_radius_idx=0.0,
        edge_step=1.0,
        quantum_candidates=4,
        quantum_candidate_radius=1,
        quantum_iters=1,
        quantum_shots=128,
        quantum_best_rounds=2,
        quantum_score_margin=0.0,
        quantum_selector="coherent-score-table",
        coherent_max_candidates=4,
        coherent_simulator_method="statevector",
        rng_seed=3,
    )

    assert path is not None
    assert stats["success"] is True
    assert stats["quantum_selector"] == "coherent-score-table"
    assert stats["coherent_circuit_qubits_max"] > 0
