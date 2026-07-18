"""
coherent_joint_score_selector.py

Experimental coherent joint-data selector for grid qRRT.

The circuit does not receive classically computed candidate scores or a list of
improving candidate indices. Instead it performs the following reversible work:

    |candidate index>|0> -> |candidate index>|local joint offsets>
    -> |candidate index>|local joint offsets>|integer cost>
    -> phase mark if cost(candidate) < cost(incumbent)
    -> uncompute the cost and joint-offset data
    -> Grover diffusion on the candidate-index register

Candidate generation and MoveIt collision/edge filtering remain classical.
The coherent score used here is a quantum-friendly squared-distance surrogate:

    cost(c) = w_r ||c - q_rand||_2^2 + w_g ||c - q_goal||_2^2

Lower cost is better. This removes square-root circuits while retaining the
same target-plus-goal intent as the original Euclidean progress score. The
classical matched selector can use the same score mode for a fair comparison.

The local radius-four neighborhood is encoded through per-joint offsets. With
radius four, every joint offset lies in {-4,...,+4}, so only four data qubits
are needed for one joint even when the global grid has 49 bins per joint. The
six joints are loaded and processed sequentially to keep the live qubit count
smaller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import IntegerComparator
from qiskit.synthesis import synth_qft_full
from qiskit_aer import AerSimulator

from qrrt_planner.grid_quantum_sampler import GridIndex, QuantumSelectionResult


@dataclass(frozen=True)
class CoherentJointRoundResult:
    """Diagnostics and empirical index weights from one coherent round."""

    probabilities: np.ndarray
    counts: dict[str, int]
    n_qubits: int
    logical_depth: int
    transpiled_depth: int
    offset_bits: int
    cost_bits: int
    usable_shots: int
    padding_shots: int


def _num_qubits_for_values(n_values: int) -> int:
    if n_values < 1:
        raise ValueError("n_values must be positive")
    return max(1, int(math.ceil(math.log2(max(2, n_values)))))


def coherent_squared_distance_cost(
    candidate_idx: GridIndex,
    target_idx: GridIndex,
    goal_idx: GridIndex,
    target_weight: int = 1,
    goal_weight: int = 1,
) -> int:
    """Return the integer squared-distance cost used by the coherent oracle."""
    if len(candidate_idx) != len(target_idx) or len(candidate_idx) != len(goal_idx):
        raise ValueError("candidate, target, and goal dimensions must match")
    if target_weight < 0 or goal_weight < 0:
        raise ValueError("coherent weights must be nonnegative integers")

    return int(
        sum(
            int(target_weight) * (int(candidate_idx[j]) - int(target_idx[j])) ** 2
            + int(goal_weight) * (int(candidate_idx[j]) - int(goal_idx[j])) ** 2
            for j in range(len(candidate_idx))
        )
    )


def coherent_squared_distance_score(
    candidate_idx: GridIndex,
    target_idx: GridIndex,
    goal_idx: GridIndex,
    target_weight: int = 1,
    goal_weight: int = 1,
) -> float:
    """Return a higher-is-better score compatible with planner diagnostics."""
    return -float(
        coherent_squared_distance_cost(
            candidate_idx,
            target_idx,
            goal_idx,
            target_weight=target_weight,
            goal_weight=goal_weight,
        )
    )


def _apply_multi_target_x_vchain(
    circuit: QuantumCircuit,
    controls: Sequence,
    targets: Sequence,
    ancillas: Sequence,
) -> None:
    """Flip multiple targets when all controls are one, using shared ancillas."""
    controls = list(controls)
    targets = list(targets)
    ancillas = list(ancillas)

    if not targets:
        return
    if not controls:
        circuit.x(targets)
        return
    if len(controls) == 1:
        for target in targets:
            circuit.cx(controls[0], target)
        return

    needed = len(controls) - 1
    if len(ancillas) < needed:
        raise ValueError(
            f"Need {needed} QROM work qubits for {len(controls)} controls; "
            f"received {len(ancillas)}"
        )

    circuit.ccx(controls[0], controls[1], ancillas[0])
    for i in range(2, len(controls)):
        circuit.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])

    full_control = ancillas[len(controls) - 2]
    for target in targets:
        circuit.cx(full_control, target)

    for i in range(len(controls) - 1, 1, -1):
        circuit.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])
    circuit.ccx(controls[0], controls[1], ancillas[0])


def _apply_qrom_xor(
    circuit: QuantumCircuit,
    address_qubits: Sequence,
    value_qubits: Sequence,
    values: Sequence[int],
    work_qubits: Sequence,
) -> None:
    """Reversibly XOR-load an integer table by address."""
    address_qubits = list(address_qubits)
    value_qubits = list(value_qubits)

    if not address_qubits or not value_qubits:
        raise ValueError("QROM address and value registers must be nonempty")

    capacity = 1 << len(value_qubits)
    if len(values) > (1 << len(address_qubits)):
        raise ValueError("QROM table is larger than the address space")

    for address, raw_value in enumerate(values):
        value = int(raw_value)
        if value < 0 or value >= capacity:
            raise ValueError(
                f"QROM value {value} does not fit in {len(value_qubits)} qubits"
            )
        if value == 0:
            continue

        flipped = []
        for bit, qubit in enumerate(address_qubits):
            if ((address >> bit) & 1) == 0:
                circuit.x(qubit)
                flipped.append(qubit)

        targets = [
            qubit
            for bit, qubit in enumerate(value_qubits)
            if ((value >> bit) & 1) == 1
        ]
        _apply_multi_target_x_vchain(
            circuit,
            controls=address_qubits,
            targets=targets,
            ancillas=work_qubits,
        )

        for qubit in reversed(flipped):
            circuit.x(qubit)


def _apply_fourier_register_add(
    circuit: QuantumCircuit,
    addend_qubits: Sequence,
    sum_qubits: Sequence,
) -> None:
    """Add an integer register into a sum register already in the QFT basis."""
    addend_qubits = list(addend_qubits)
    sum_qubits = list(sum_qubits)

    for source_bit in range(min(len(addend_qubits), len(sum_qubits))):
        for offset in range(len(sum_qubits) - source_bit):
            circuit.cp(
                math.pi / (2**offset),
                addend_qubits[source_bit],
                sum_qubits[source_bit + offset],
            )


def _apply_index_diffusion(circuit: QuantumCircuit, index_qubits: Sequence) -> None:
    """Apply standard Grover diffusion to the candidate-index register."""
    index_qubits = list(index_qubits)
    circuit.h(index_qubits)
    circuit.x(index_qubits)

    if len(index_qubits) == 1:
        circuit.z(index_qubits[0])
    else:
        target = index_qubits[-1]
        circuit.h(target)
        circuit.mcx(index_qubits[:-1], target)
        circuit.h(target)

    circuit.x(index_qubits)
    circuit.h(index_qubits)


def _validate_integer_weight(value: float, name: str) -> int:
    rounded = int(round(float(value)))
    if rounded < 0 or not math.isclose(float(value), float(rounded), abs_tol=1e-12):
        raise ValueError(
            f"{name} must be a nonnegative integer for coherent joint arithmetic; "
            f"received {value}"
        )
    return rounded


def _build_cost_compute_circuit(
    padded_candidates: Sequence[GridIndex],
    near_idx: GridIndex,
    target_idx: GridIndex,
    goal_idx: GridIndex,
    candidate_radius: int,
    target_weight: int,
    goal_weight: int,
    quantization_shift_bits: int,
) -> tuple[QuantumCircuit, int, int, int, list[int]]:
    """Build reversible joint-offset loading and squared-cost accumulation."""
    if candidate_radius < 0:
        raise ValueError("candidate_radius must be nonnegative")
    if quantization_shift_bits < 0:
        raise ValueError("quantization_shift_bits must be nonnegative")

    dof = len(near_idx)
    if dof < 1:
        raise ValueError("At least one joint dimension is required")
    for candidate in padded_candidates:
        if len(candidate) != dof:
            raise ValueError("All candidates must have the same dimension as near_idx")

    n_index = _num_qubits_for_values(len(padded_candidates))
    offset_bits = _num_qubits_for_values(2 * candidate_radius + 1)

    offset_codes_by_joint: list[list[int]] = []
    contribution_tables: list[list[int]] = []
    per_joint_bases: list[int] = []
    max_shifted_cost = 0

    for joint_number in range(dof):
        codes = []
        for candidate in padded_candidates:
            offset = int(candidate[joint_number]) - int(near_idx[joint_number])
            if offset < -candidate_radius or offset > candidate_radius:
                raise ValueError(
                    "Candidate lies outside the configured local radius: "
                    f"joint {joint_number}, offset {offset}, radius {candidate_radius}"
                )
            codes.append(offset + candidate_radius)
        offset_codes_by_joint.append(codes)

        unique_codes = sorted(set(codes))
        raw_contributions: dict[int, int] = {}
        for code in unique_codes:
            absolute_joint_index = int(near_idx[joint_number]) + code - candidate_radius
            raw_contributions[code] = (
                int(target_weight)
                * (absolute_joint_index - int(target_idx[joint_number])) ** 2
                + int(goal_weight)
                * (absolute_joint_index - int(goal_idx[joint_number])) ** 2
            )

        base = min(raw_contributions.values())
        per_joint_bases.append(base)

        table = [0] * (1 << offset_bits)
        for code, raw in raw_contributions.items():
            shifted = (int(raw) - int(base)) >> quantization_shift_bits
            table[code] = int(shifted)

        contribution_tables.append(table)
        max_shifted_cost += max(table)

    cost_bits = _num_qubits_for_values(max_shifted_cost + 1)
    n_work = max(n_index, offset_bits) - 1

    index = QuantumRegister(n_index, "index")
    qrom_work = QuantumRegister(n_work, "qrom_work")
    joint_offset = QuantumRegister(offset_bits, "joint_offset")
    contribution = QuantumRegister(cost_bits, "contribution")
    cost = QuantumRegister(cost_bits, "cost")

    circuit = QuantumCircuit(
        index,
        qrom_work,
        joint_offset,
        contribution,
        cost,
        name="compute_joint_cost",
    )

    circuit.append(
        synth_qft_full(cost_bits, do_swaps=False).to_gate(label="QFT"),
        cost,
    )

    for joint_number in range(dof):
        _apply_qrom_xor(
            circuit,
            address_qubits=index,
            value_qubits=joint_offset,
            values=offset_codes_by_joint[joint_number],
            work_qubits=qrom_work,
        )
        _apply_qrom_xor(
            circuit,
            address_qubits=joint_offset,
            value_qubits=contribution,
            values=contribution_tables[joint_number],
            work_qubits=qrom_work,
        )
        _apply_fourier_register_add(circuit, contribution, cost)
        _apply_qrom_xor(
            circuit,
            address_qubits=joint_offset,
            value_qubits=contribution,
            values=contribution_tables[joint_number],
            work_qubits=qrom_work,
        )
        _apply_qrom_xor(
            circuit,
            address_qubits=index,
            value_qubits=joint_offset,
            values=offset_codes_by_joint[joint_number],
            work_qubits=qrom_work,
        )

    circuit.append(
        synth_qft_full(cost_bits, do_swaps=False, inverse=True).to_gate(label="IQFT"),
        cost,
    )

    return circuit, offset_bits, cost_bits, sum(per_joint_bases), per_joint_bases


def build_coherent_joint_score_circuit(
    candidates: Sequence[GridIndex],
    near_idx: GridIndex,
    target_idx: GridIndex,
    goal_idx: GridIndex,
    incumbent_position: int,
    n_iters: int = 1,
    candidate_radius: int = 4,
    target_weight: float = 1.0,
    goal_weight: float = 1.0,
    quantization_shift_bits: int = 0,
) -> tuple[QuantumCircuit, dict[str, int]]:
    """Build the measured coherent joint-score Grover circuit."""
    if not candidates:
        raise ValueError("candidates must not be empty")
    if incumbent_position < 0 or incumbent_position >= len(candidates):
        raise ValueError("incumbent_position is out of range")
    if n_iters < 0:
        raise ValueError("n_iters must be nonnegative")

    target_weight_int = _validate_integer_weight(target_weight, "target_weight")
    goal_weight_int = _validate_integer_weight(goal_weight, "goal_weight")

    n_states = len(candidates)
    n_index = _num_qubits_for_values(n_states)
    padded_size = 1 << n_index
    incumbent = tuple(int(x) for x in candidates[incumbent_position])
    padded_candidates = [tuple(int(x) for x in c) for c in candidates]
    padded_candidates.extend([incumbent] * (padded_size - n_states))

    compute, offset_bits, cost_bits, base_total, per_joint_bases = (
        _build_cost_compute_circuit(
            padded_candidates=padded_candidates,
            near_idx=near_idx,
            target_idx=target_idx,
            goal_idx=goal_idx,
            candidate_radius=candidate_radius,
            target_weight=target_weight_int,
            goal_weight=goal_weight_int,
            quantization_shift_bits=quantization_shift_bits,
        )
    )

    incumbent_shifted_cost = 0
    for joint_number in range(len(near_idx)):
        raw = (
            target_weight_int
            * (int(incumbent[joint_number]) - int(target_idx[joint_number])) ** 2
            + goal_weight_int
            * (int(incumbent[joint_number]) - int(goal_idx[joint_number])) ** 2
        )
        incumbent_shifted_cost += (
            int(raw) - int(per_joint_bases[joint_number])
        ) >> quantization_shift_bits

    index = QuantumRegister(n_index, "index")
    qrom_work = QuantumRegister(max(n_index, offset_bits) - 1, "qrom_work")
    joint_offset = QuantumRegister(offset_bits, "joint_offset")
    contribution = QuantumRegister(cost_bits, "contribution")
    cost = QuantumRegister(cost_bits, "cost")
    phase_flag = QuantumRegister(1, "phase")

    comparator = IntegerComparator(
        num_state_qubits=cost_bits,
        value=int(incumbent_shifted_cost),
        geq=True,
    )
    comparator_ancilla = (
        QuantumRegister(comparator.num_ancillas, "cmp_anc")
        if comparator.num_ancillas > 0
        else None
    )
    measured_index = ClassicalRegister(n_index, "meas_index")

    circuit_registers = [
        index,
        qrom_work,
        joint_offset,
        contribution,
        cost,
        phase_flag,
    ]
    if comparator_ancilla is not None:
        circuit_registers.append(comparator_ancilla)
    circuit_registers.append(measured_index)
    circuit = QuantumCircuit(*circuit_registers)
    circuit.h(index)

    compute_qubits = (
        list(index)
        + list(qrom_work)
        + list(joint_offset)
        + list(contribution)
        + list(cost)
    )
    comparator_qubits = list(cost) + list(phase_flag)
    if comparator_ancilla is not None:
        comparator_qubits += list(comparator_ancilla)

    for _ in range(n_iters):
        circuit.compose(compute, compute_qubits, inplace=True)

        # Comparator flag is one for cost >= incumbent. Phase-mark the opposite
        # condition, cost < incumbent, by applying a Z phase to flag == 0.
        circuit.compose(comparator, comparator_qubits, inplace=True)
        circuit.x(phase_flag[0])
        circuit.z(phase_flag[0])
        circuit.x(phase_flag[0])
        circuit.compose(comparator.inverse(), comparator_qubits, inplace=True)

        circuit.compose(compute.inverse(), compute_qubits, inplace=True)
        _apply_index_diffusion(circuit, index)

    circuit.measure(index, measured_index)

    metadata = {
        "n_candidates": int(n_states),
        "padded_basis_size": int(padded_size),
        "index_bits": int(n_index),
        "offset_bits": int(offset_bits),
        "cost_bits": int(cost_bits),
        "incumbent_shifted_cost": int(incumbent_shifted_cost),
        "cost_base_total": int(base_total),
        "quantization_shift_bits": int(quantization_shift_bits),
    }
    return circuit, metadata


def coherent_joint_score_weights(
    candidates: Sequence[GridIndex],
    near_idx: GridIndex,
    target_idx: GridIndex,
    goal_idx: GridIndex,
    incumbent_position: int,
    n_iters: int = 1,
    shots: int = 128,
    candidate_radius: int = 4,
    target_weight: float = 1.0,
    goal_weight: float = 1.0,
    quantization_shift_bits: int = 0,
    seed_simulator: int | None = None,
    simulator_method: str = "matrix_product_state",
    optimization_level: int = 0,
    mps_threads: int = 1,
) -> CoherentJointRoundResult:
    """Execute one coherent joint-score Grover round and return index weights."""
    if shots < 1:
        raise ValueError("shots must be positive")
    if optimization_level not in {0, 1, 2, 3}:
        raise ValueError("optimization_level must be 0, 1, 2, or 3")
    if mps_threads < 1:
        raise ValueError("mps_threads must be positive")

    circuit, metadata = build_coherent_joint_score_circuit(
        candidates=candidates,
        near_idx=near_idx,
        target_idx=target_idx,
        goal_idx=goal_idx,
        incumbent_position=incumbent_position,
        n_iters=n_iters,
        candidate_radius=candidate_radius,
        target_weight=target_weight,
        goal_weight=goal_weight,
        quantization_shift_bits=quantization_shift_bits,
    )

    backend_options = {}
    if simulator_method == "matrix_product_state":
        backend_options.update(
            {
                "mps_omp_threads": int(mps_threads),
                "max_parallel_threads": int(mps_threads),
            }
        )
    backend = AerSimulator(method=simulator_method, **backend_options)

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

    n_states = len(candidates)
    usable_counts = np.zeros(n_states, dtype=float)
    padding_shots = 0

    for bitstring, count in counts.items():
        clean = bitstring.replace(" ", "")
        index_value = int(clean, 2)
        if index_value < n_states:
            usable_counts[index_value] += int(count)
        else:
            padding_shots += int(count)

    usable_shots = int(usable_counts.sum())
    probabilities = (
        usable_counts / float(usable_shots)
        if usable_shots > 0
        else np.zeros(n_states, dtype=float)
    )

    return CoherentJointRoundResult(
        probabilities=probabilities,
        counts={str(key): int(value) for key, value in counts.items()},
        n_qubits=int(circuit.num_qubits),
        logical_depth=int(circuit.depth()),
        transpiled_depth=int(compiled.depth()),
        offset_bits=int(metadata["offset_bits"]),
        cost_bits=int(metadata["cost_bits"]),
        usable_shots=int(usable_shots),
        padding_shots=int(padding_shots),
    )


def coherent_joint_select_grid_candidate(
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
    score_margin: float = 0.0,
    max_candidates: int = 64,
    candidate_radius: int = 4,
    quantization_shift_bits: int = 0,
    simulator_method: str = "matrix_product_state",
    optimization_level: int = 0,
    mps_threads: int = 1,
    initial_incumbent_position: int | None = None,
) -> QuantumSelectionResult:
    """Select a candidate using coherent joint loading, arithmetic, and comparison.

    The selector deliberately does not score all candidates classically and does
    not construct a classical marked set. Only the randomly selected incumbent
    and the measured proposal are evaluated classically for control flow and a
    final safety check.
    """
    if not candidates:
        raise ValueError("No candidates provided to coherent joint selector")
    if len(candidates) > max_candidates:
        raise ValueError(
            f"Received {len(candidates)} candidates, exceeding the coherent "
            f"joint selector limit of {max_candidates}"
        )
    if quantization_shift_bits != 0 and score_margin != 0.0:
        raise ValueError(
            "Use score_margin=0 when quantization_shift_bits is nonzero; "
            "the quantized cost unit differs from the exact cost unit."
        )

    target_weight_int = _validate_integer_weight(target_weight, "target_weight")
    goal_weight_int = _validate_integer_weight(goal_weight, "goal_weight")
    best_rounds = max(1, int(best_rounds))

    if initial_incumbent_position is None:
        incumbent_pos = int(rng.integers(0, len(candidates)))
    else:
        incumbent_pos = int(initial_incumbent_position)
        if incumbent_pos < 0 or incumbent_pos >= len(candidates):
            raise ValueError("initial_incumbent_position is out of range")
    incumbent_cost = coherent_squared_distance_cost(
        candidates[incumbent_pos],
        target_idx,
        goal_idx,
        target_weight=target_weight_int,
        goal_weight=goal_weight_int,
    )
    initial_pos = incumbent_pos
    initial_score = -float(incumbent_cost)

    grover_rounds = 0
    improved = False
    circuit_qubits_max = 0
    transpiled_depth_total = 0
    usable_shots_total = 0
    padding_shots_total = 0
    nonimproving_proposals = 0
    cost_bits_max = 0

    integer_margin = int(math.ceil(max(0.0, float(score_margin))))

    for _ in range(best_rounds):
        simulator_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
        round_result = coherent_joint_score_weights(
            candidates=candidates,
            near_idx=near_idx,
            target_idx=target_idx,
            goal_idx=goal_idx,
            incumbent_position=incumbent_pos,
            n_iters=n_iters,
            shots=shots,
            candidate_radius=candidate_radius,
            target_weight=target_weight_int,
            goal_weight=goal_weight_int,
            quantization_shift_bits=quantization_shift_bits,
            seed_simulator=simulator_seed,
            simulator_method=simulator_method,
            optimization_level=optimization_level,
            mps_threads=mps_threads,
        )

        grover_rounds += 1
        circuit_qubits_max = max(circuit_qubits_max, round_result.n_qubits)
        transpiled_depth_total += round_result.transpiled_depth
        usable_shots_total += round_result.usable_shots
        padding_shots_total += round_result.padding_shots
        cost_bits_max = max(cost_bits_max, round_result.cost_bits)

        probabilities = np.asarray(round_result.probabilities, dtype=float)
        probability_mass = float(probabilities.sum())
        if probability_mass <= 0.0 or not np.isfinite(probability_mass):
            break

        proposal_pos = int(rng.choice(len(candidates), p=probabilities / probability_mass))
        proposal_cost = coherent_squared_distance_cost(
            candidates[proposal_pos],
            target_idx,
            goal_idx,
            target_weight=target_weight_int,
            goal_weight=goal_weight_int,
        )

        if proposal_cost < incumbent_cost - integer_margin:
            incumbent_pos = proposal_pos
            incumbent_cost = proposal_cost
            improved = True
        else:
            # No classical marked-set enumeration is performed. A non-improving
            # outcome can mean either that no better state exists or that finite
            # shots/Grover rotation returned an unmarked state.
            nonimproving_proposals += 1
            break

    return QuantumSelectionResult(
        candidate=candidates[incumbent_pos],
        candidate_position=int(incumbent_pos),
        selected_score=-float(incumbent_cost),
        initial_position=int(initial_pos),
        initial_score=float(initial_score),
        marked_count_total=0,
        grover_rounds=int(grover_rounds),
        improved=bool(improved),
        selector_kind="coherent-joint-score",
        circuit_qubits_max=int(circuit_qubits_max),
        transpiled_depth_total=int(transpiled_depth_total),
        usable_shots_total=int(usable_shots_total),
        padding_shots_total=int(padding_shots_total),
        nonimproving_proposals=int(nonimproving_proposals),
        score_table_bits=int(cost_bits_max),
    )
