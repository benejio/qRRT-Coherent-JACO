"""
coherent_quantum_selector.py

Summary:
    Experimental coherent score-table selector for the grid qRRT planner.

    Unlike the existing marked-list selector, this module does not pass a list
    of improving candidate indices to the Grover oracle. Instead, it builds a
    reversible score-table lookup:

        |candidate index>|0> -> |candidate index>|score rank>

    A reversible integer comparator then checks whether the loaded score rank
    beats the current incumbent threshold. The comparison result is converted
    into a phase mark, uncomputed, and followed by Grover diffusion.

    This is a real coherent marked-set construction over a quantum-accessible
    score table. It is still an intermediate prototype: Python computes the
    candidate scores before circuit construction, and the circuit loads those
    scores through a QROM-style lookup. A future coordinate-arithmetic oracle
    would load joint values and calculate the score itself.

    The QROM implementation below uses multi-controlled gates and therefore has
    O(N) circuit-construction cost for N candidates. It demonstrates coherent
    comparison semantics, but it does not by itself establish end-to-end query
    advantage.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import IntegerComparator
from qiskit_aer import AerSimulator

from qrrt_planner.grid_quantum_sampler import (
    GridIndex,
    QuantumSelectionResult,
    candidate_extension_score,
)


@dataclass(frozen=True)
class CoherentRoundResult:
    """Diagnostics and empirical weights from one coherent Grover round."""

    probabilities: np.ndarray
    counts: dict[str, int]
    n_qubits: int
    logical_depth: int
    transpiled_depth: int
    score_bits: int
    usable_shots: int
    padding_shots: int


def _num_index_qubits(n_states: int) -> int:
    """Return the number of qubits needed to index at least n_states items."""
    if n_states < 1:
        raise ValueError("n_states must be positive")
    return int(math.ceil(math.log2(max(2, n_states))))


def _score_rank_table(scores: Sequence[float]) -> Tuple[List[float], List[int]]:
    """
    Convert floating-point scores into exact order-preserving integer ranks.

    Equal scores receive equal ranks. The ranking preserves every comparison
    of the form score_i > threshold, while requiring fewer qubits than a fixed
    point representation of the original floating-point scores.
    """
    if not scores:
        raise ValueError("scores must not be empty")

    unique_scores = sorted(set(float(score) for score in scores))
    rank_by_score = {score: rank for rank, score in enumerate(unique_scores)}
    ranks = [rank_by_score[float(score)] for score in scores]
    return unique_scores, ranks


def _apply_qrom_xor(
    circuit: QuantumCircuit,
    address_qubits: Sequence,
    value_qubits: Sequence,
    values: Sequence[int],
) -> None:
    """
    XOR-load an integer table into a value register.

    For each listed address i, this applies:

        |i>|y> -> |i>|y XOR values[i]>

    Applying the same operation again uncomputes the lookup. Addresses beyond
    len(values) are padding states and leave the value register unchanged.
    """
    if not address_qubits:
        raise ValueError("address_qubits must not be empty")
    if not value_qubits:
        raise ValueError("value_qubits must not be empty")

    max_value = 1 << len(value_qubits)

    for address, value in enumerate(values):
        value = int(value)
        if value < 0 or value >= max_value:
            raise ValueError(
                f"QROM value {value} does not fit in {len(value_qubits)} qubits"
            )
        if value == 0:
            continue

        zero_controls = []
        for bit, qubit in enumerate(address_qubits):
            if ((address >> bit) & 1) == 0:
                circuit.x(qubit)
                zero_controls.append(qubit)

        for bit, target in enumerate(value_qubits):
            if ((value >> bit) & 1) == 0:
                continue
            if len(address_qubits) == 1:
                circuit.cx(address_qubits[0], target)
            else:
                circuit.mcx(list(address_qubits), target)

        for qubit in reversed(zero_controls):
            circuit.x(qubit)


def _apply_index_diffusion(circuit: QuantumCircuit, index_qubits: Sequence) -> None:
    """Apply Grover diffusion to the candidate-index register only."""
    n_qubits = len(index_qubits)
    if n_qubits < 1:
        raise ValueError("index_qubits must not be empty")

    circuit.h(list(index_qubits))
    circuit.x(list(index_qubits))

    if n_qubits == 1:
        circuit.z(index_qubits[0])
    else:
        target = index_qubits[-1]
        controls = list(index_qubits[:-1])
        circuit.h(target)
        circuit.mcx(controls, target)
        circuit.h(target)

    circuit.x(list(index_qubits))
    circuit.h(list(index_qubits))


def build_coherent_score_table_circuit(
    score_ranks: Sequence[int],
    threshold_rank: int,
    n_iters: int,
) -> Tuple[QuantumCircuit, int]:
    """
    Build a measured Grover circuit with coherent score lookup and comparison.

    Args:
        score_ranks:
            One nonnegative integer score rank per usable candidate.
        threshold_rank:
            First rank considered improving. The comparator marks ranks greater
            than or equal to this value.
        n_iters:
            Number of Grover oracle-plus-diffusion rounds.

    Returns:
        circuit:
            Measured circuit. Only the candidate-index register is measured.
        score_bits:
            Number of qubits used by the score-rank register.
    """
    if not score_ranks:
        raise ValueError("score_ranks must not be empty")
    if n_iters < 0:
        raise ValueError("n_iters must be nonnegative")

    n_states = len(score_ranks)
    n_index = _num_index_qubits(n_states)
    max_rank = max(int(rank) for rank in score_ranks)
    score_bits = max(1, int(math.ceil(math.log2(max(2, max_rank + 1)))))

    if threshold_rank < 0 or threshold_rank >= (1 << score_bits):
        raise ValueError(
            f"threshold_rank {threshold_rank} does not fit in {score_bits} qubits"
        )

    index = QuantumRegister(n_index, "index")
    score = QuantumRegister(score_bits, "score")
    phase_flag = QuantumRegister(1, "phase")

    comparator = IntegerComparator(
        num_state_qubits=score_bits,
        value=int(threshold_rank),
        geq=True,
    )

    ancilla = None
    if comparator.num_ancillas > 0:
        ancilla = QuantumRegister(comparator.num_ancillas, "cmp_anc")

    measured_index = ClassicalRegister(n_index, "meas_index")

    registers = [index, score, phase_flag]
    if ancilla is not None:
        registers.append(ancilla)
    registers.append(measured_index)

    circuit = QuantumCircuit(*registers)
    circuit.h(index)

    comparator_qubits = list(score) + list(phase_flag)
    if ancilla is not None:
        comparator_qubits += list(ancilla)

    for _ in range(n_iters):
        # Coherently load score ranks by candidate index.
        _apply_qrom_xor(circuit, list(index), list(score), score_ranks)

        # Mark score >= threshold_rank using a reversible comparator.
        circuit.compose(comparator, comparator_qubits, inplace=True)
        circuit.z(phase_flag[0])
        circuit.compose(comparator.inverse(), comparator_qubits, inplace=True)

        # Uncompute the score table and diffuse only the index register.
        _apply_qrom_xor(circuit, list(index), list(score), score_ranks)
        _apply_index_diffusion(circuit, list(index))

    circuit.measure(index, measured_index)
    return circuit, score_bits


def coherent_score_table_weights(
    scores: Sequence[float],
    incumbent_score: float,
    score_margin: float = 0.0,
    n_iters: int = 1,
    shots: int = 128,
    seed_simulator: int | None = None,
    simulator_method: str = "matrix_product_state",
    optimization_level: int = 0,
) -> CoherentRoundResult | None:
    """
    Return empirical candidate weights from one coherent score-comparison round.

    The function never constructs or passes a list of marked indices. It builds
    an order-preserving score-rank table, loads ranks coherently, and compares
    them with the incumbent threshold inside the circuit.

    Returns None when no score exceeds incumbent_score + score_margin.
    """
    if len(scores) < 1:
        raise ValueError("scores must not be empty")
    if shots < 1:
        raise ValueError("shots must be positive")
    if optimization_level not in {0, 1, 2, 3}:
        raise ValueError("optimization_level must be 0, 1, 2, or 3")

    unique_scores, score_ranks = _score_rank_table(scores)

    # bisect_right returns the first unique score strictly greater than the
    # incumbent threshold. This exactly implements score > incumbent + margin.
    threshold_rank = bisect_right(
        unique_scores,
        float(incumbent_score) + float(score_margin),
    )

    if threshold_rank >= len(unique_scores):
        return None

    circuit, score_bits = build_coherent_score_table_circuit(
        score_ranks=score_ranks,
        threshold_rank=threshold_rank,
        n_iters=n_iters,
    )

    backend = AerSimulator(method=simulator_method)
    compiled = transpile(
        circuit,
        backend,
        optimization_level=optimization_level,
        seed_transpiler=seed_simulator,
    )

    result = backend.run(
        compiled,
        shots=shots,
        seed_simulator=seed_simulator,
    ).result()
    counts = result.get_counts()

    n_states = len(scores)
    usable_counts = np.zeros(n_states, dtype=float)
    padding_shots = 0

    for bitstring, count in counts.items():
        clean = bitstring.replace(" ", "")
        index = int(clean, 2)
        if index < n_states:
            usable_counts[index] += int(count)
        else:
            padding_shots += int(count)

    usable_shots = int(usable_counts.sum())
    if usable_shots > 0:
        probabilities = usable_counts / float(usable_shots)
    else:
        probabilities = np.zeros(n_states, dtype=float)

    return CoherentRoundResult(
        probabilities=probabilities,
        counts={str(k): int(v) for k, v in counts.items()},
        n_qubits=int(circuit.num_qubits),
        logical_depth=int(circuit.depth()),
        transpiled_depth=int(compiled.depth()),
        score_bits=int(score_bits),
        usable_shots=int(usable_shots),
        padding_shots=int(padding_shots),
    )


def coherent_select_grid_candidate(
    candidates: Sequence[GridIndex],
    near_idx: GridIndex,
    target_idx: GridIndex,
    goal_idx: GridIndex,
    rng: np.random.Generator,
    n_iters: int = 1,
    shots: int = 128,
    target_weight: float = 1.0,
    goal_weight: float = 1.0,
    best_rounds: int = 3,
    score_margin: float = 1e-9,
    max_candidates: int = 64,
    simulator_method: str = "matrix_product_state",
    optimization_level: int = 0,
) -> QuantumSelectionResult:
    """
    Select a grid candidate with coherent score lookup and comparison.

    Candidate generation, MoveIt filtering, and floating-point score evaluation
    remain classical. The circuit receives no classical improving-index list.
    Instead, score ranks are loaded coherently and compared with the incumbent
    threshold inside the Grover oracle.

    Because the explicit QROM uses O(N) controlled gates, this experimental
    selector is intentionally limited to small candidate sets by default.
    """
    if not candidates:
        raise ValueError("No candidates provided to coherent selector")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    if len(candidates) > max_candidates:
        raise ValueError(
            "Coherent selector received "
            f"{len(candidates)} candidates, exceeding the configured limit "
            f"of {max_candidates}. Reduce --quantum-candidates or raise "
            "--coherent-max-candidates only after checking simulator memory "
            "and circuit depth."
        )

    best_rounds = max(1, int(best_rounds))

    scores = [
        candidate_extension_score(
            candidate_idx=candidate,
            near_idx=near_idx,
            target_idx=target_idx,
            goal_idx=goal_idx,
            target_weight=target_weight,
            goal_weight=goal_weight,
        )
        for candidate in candidates
    ]

    incumbent_pos = int(rng.integers(0, len(candidates)))
    incumbent_score = float(scores[incumbent_pos])
    initial_pos = incumbent_pos
    initial_score = incumbent_score

    marked_count_total = 0
    grover_rounds = 0
    improved = False
    circuit_qubits_max = 0
    transpiled_depth_total = 0
    usable_shots_total = 0
    padding_shots_total = 0
    nonimproving_proposals = 0
    score_table_bits = 0

    for _ in range(best_rounds):
        # This count is recorded only for diagnostics. It is not supplied to the
        # circuit and no marked-index list is constructed.
        marked_count = sum(
            1
            for score in scores
            if float(score) > incumbent_score + float(score_margin)
        )
        marked_count_total += marked_count

        if marked_count == 0:
            break

        simulator_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
        round_result = coherent_score_table_weights(
            scores=scores,
            incumbent_score=incumbent_score,
            score_margin=score_margin,
            n_iters=n_iters,
            shots=shots,
            seed_simulator=simulator_seed,
            simulator_method=simulator_method,
            optimization_level=optimization_level,
        )

        if round_result is None:
            break

        grover_rounds += 1
        circuit_qubits_max = max(circuit_qubits_max, round_result.n_qubits)
        transpiled_depth_total += round_result.transpiled_depth
        usable_shots_total += round_result.usable_shots
        padding_shots_total += round_result.padding_shots
        score_table_bits = max(score_table_bits, round_result.score_bits)

        probabilities = np.asarray(round_result.probabilities, dtype=float)
        probability_mass = float(probabilities.sum())

        if probability_mass <= 0.0 or not np.isfinite(probability_mass):
            # If every measured shot lands on padding, keep the incumbent.
            break

        probabilities = probabilities / probability_mass
        proposal_pos = int(rng.choice(len(candidates), p=probabilities))
        proposal_score = float(scores[proposal_pos])

        if proposal_score > incumbent_score + float(score_margin):
            incumbent_pos = proposal_pos
            incumbent_score = proposal_score
            improved = True
        else:
            # A finite-shot Grover measurement can return a non-improving state.
            # Keep the incumbent and stop this improvement search.
            nonimproving_proposals += 1
            break

    return QuantumSelectionResult(
        candidate=candidates[incumbent_pos],
        candidate_position=int(incumbent_pos),
        selected_score=float(incumbent_score),
        initial_position=int(initial_pos),
        initial_score=float(initial_score),
        marked_count_total=int(marked_count_total),
        grover_rounds=int(grover_rounds),
        improved=bool(improved),
        selector_kind="coherent-score-table",
        circuit_qubits_max=int(circuit_qubits_max),
        transpiled_depth_total=int(transpiled_depth_total),
        usable_shots_total=int(usable_shots_total),
        padding_shots_total=int(padding_shots_total),
        nonimproving_proposals=int(nonimproving_proposals),
        score_table_bits=int(score_table_bits),
    )
