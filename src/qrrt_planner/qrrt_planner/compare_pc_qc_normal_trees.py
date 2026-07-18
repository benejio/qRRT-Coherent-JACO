"""
compare_pc_qc_normal_trees.py

Summary:
    Diagnostic runner that compares the normal matched-classical selector
    against the normal Grover-guided selector in lockstep.

    Unlike compare_pc_qc_goal_closest.py, this script does not bypass the
    selectors. It runs each planner side-by-side with shared planner-level
    random choices and shared per-iteration selector seeds. This keeps q_rand,
    q_near, candidate ordering, and initial incumbent matched until the actual
    selector decision differs. It logs the first selected-node divergence.

    Purpose:
        Answer whether the normal PC and QC selectors produce the same tree,
        and if not, show the first selected-node divergence.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import rclpy

from qrrt_planner.crrt_grid import (
    choose_matched_classical_candidate,
    grid_goal_reached as pc_grid_goal_reached,
    local_candidate_set as pc_local_candidate_set,
    nearest_index_in_tree as pc_nearest_index_in_tree,
)
from qrrt_planner.grid_joint_space import (
    GridIndex,
    make_grid_edge_checker,
    make_grid_validity_checker,
    make_joint_bins,
    nearest_valid_grid_index,
    q_to_grid,
    total_grid_states,
)
from qrrt_planner.grid_quantum_sampler import quantum_select_grid_candidate
from qrrt_planner.moveit_collision_checker import MoveItCollisionChecker
from qrrt_planner.qrrt_grid import (
    grid_goal_reached as qc_grid_goal_reached,
    local_candidate_set as qc_local_candidate_set,
    nearest_index_in_tree as qc_nearest_index_in_tree,
)


@dataclass
class DiagnosticNode:
    """Minimal tree node object with the `.idx` field expected by both helpers."""

    idx: GridIndex
    parent: Optional[int] = None


@dataclass
class StepResult:
    """One planner's result for one RRT iteration."""

    planner: str
    iteration: int
    goal_sampled: bool
    q_rand_idx: GridIndex
    random_target_valid: bool
    near_i: Optional[int]
    near_idx: Optional[GridIndex]
    candidate_count: int
    candidates: list[GridIndex]
    chosen_idx: Optional[GridIndex]
    chosen_position: Optional[int]
    chosen_score: Optional[float]
    initial_position: Optional[int]
    initial_score: Optional[float]
    marked_count: int
    improvement_rounds: int
    improved: bool
    accepted: bool
    rejection_reason: Optional[str]
    reached_goal: bool
    tree_nodes_after: int


def parse_vector(text: str, dof: int, name: str) -> np.ndarray:
    vals = [float(x.strip()) for x in text.split(",")]
    if len(vals) != dof:
        raise ValueError(f"{name} must have {dof} values")
    return np.array(vals, dtype=float)


def parse_joint_limits(text: str, dof: int):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 1:
        lo, hi = [float(x) for x in parts[0].split(":")]
        return [(lo, hi)] * dof

    if len(parts) != dof:
        raise ValueError("joint-limits must have either 1 pair or one pair per joint")

    out = []
    for p in parts:
        lo, hi = [float(x) for x in p.split(":")]
        out.append((lo, hi))
    return out


def parse_bins(text: str, dof: int):
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) == 1:
        return parts * dof

    if len(parts) != dof:
        raise ValueError("bins-per-joint must have either 1 value or one per joint")

    return parts


def sample_random_grid_index_local(
    shape: Sequence[int],
    rng: np.random.Generator,
) -> GridIndex:
    """Uniformly sample a grid index using a local NumPy RNG."""
    return tuple(int(rng.integers(0, shape[d])) for d in range(len(shape)))


def iteration_stream_seed(base_seed: int, iteration: int, stream: int) -> int:
    """Return a deterministic seed for one iteration-specific RNG stream."""
    return int(
        (
            int(base_seed)
            + 0x9E3779B9 * (int(iteration) + 1)
            + 0x85EBCA6B * int(stream)
        )
        % (2**32)
    )


def idx_distance(a: Optional[GridIndex], b: Optional[GridIndex]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def first_mismatch_position(a: Sequence[GridIndex], b: Sequence[GridIndex]) -> Optional[int]:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def candidate_sets_equal(a: Sequence[GridIndex], b: Sequence[GridIndex]) -> bool:
    """Return True when both candidate lists contain the same grid points, ignoring order."""
    return set(a) == set(b)


def write_rows(csv_path: str, rows: list[dict]) -> None:
    if not rows:
        return

    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def step_pc(
    *,
    iteration: int,
    nodes: list[DiagnosticNode],
    visited_tree: set[GridIndex],
    shape: Sequence[int],
    goal_idx: GridIndex,
    goal_sampled: bool,
    q_rand_idx: GridIndex,
    candidate_order_seed: int,
    selector_seed: int,
    is_valid_idx,
    edge_valid_idx,
    goal_sample_rate: float,
    goal_radius_idx: float,
    candidate_count: int,
    max_radius: int,
    target_weight: float,
    goal_weight: float,
    best_rounds: int,
    score_margin: float,
) -> StepResult:
    """Run one normal matched-classical RRT iteration."""
    del goal_sample_rate

    if not is_valid_idx(q_rand_idx):
        return StepResult(
            planner="pc",
            iteration=iteration,
            goal_sampled=goal_sampled,
            q_rand_idx=q_rand_idx,
            random_target_valid=False,
            near_i=None,
            near_idx=None,
            candidate_count=0,
            candidates=[],
            chosen_idx=None,
            chosen_position=None,
            chosen_score=None,
            initial_position=None,
            initial_score=None,
            marked_count=0,
            improvement_rounds=0,
            improved=False,
            accepted=False,
            rejection_reason="invalid_random_target",
            reached_goal=False,
            tree_nodes_after=len(nodes),
        )

    near_i = pc_nearest_index_in_tree(nodes, q_rand_idx)
    near_idx = nodes[near_i].idx
    candidates = pc_local_candidate_set(
        center_idx=near_idx,
        shape=shape,
        is_valid_idx=is_valid_idx,
        edge_valid_idx=edge_valid_idx,
        max_candidates=candidate_count,
        max_radius=max_radius,
        excluded=visited_tree,
    )

    if not candidates:
        return StepResult(
            planner="pc",
            iteration=iteration,
            goal_sampled=goal_sampled,
            q_rand_idx=q_rand_idx,
            random_target_valid=True,
            near_i=near_i,
            near_idx=near_idx,
            candidate_count=0,
            candidates=[],
            chosen_idx=None,
            chosen_position=None,
            chosen_score=None,
            initial_position=None,
            initial_score=None,
            marked_count=0,
            improvement_rounds=0,
            improved=False,
            accepted=False,
            rejection_reason="empty_candidate_set",
            reached_goal=False,
            tree_nodes_after=len(nodes),
        )

    candidate_order_rng = np.random.default_rng(candidate_order_seed)
    order = candidate_order_rng.permutation(len(candidates))
    candidates = [candidates[int(i)] for i in order]

    selector_rng = np.random.default_rng(selector_seed)
    selection = choose_matched_classical_candidate(
        candidates=candidates,
        near_idx=near_idx,
        target_idx=q_rand_idx,
        goal_idx=goal_idx,
        rng=selector_rng,
        target_weight=target_weight,
        goal_weight=goal_weight,
        best_rounds=best_rounds,
        score_margin=score_margin,
    )

    chosen_idx = selection.candidate
    rejection_reason = None
    accepted = False
    reached_goal = False

    if chosen_idx in visited_tree:
        rejection_reason = "duplicate"
    elif not is_valid_idx(chosen_idx):
        rejection_reason = "invalid_chosen_state"
    elif not edge_valid_idx(near_idx, chosen_idx):
        rejection_reason = "invalid_chosen_edge"
    else:
        nodes.append(DiagnosticNode(idx=chosen_idx, parent=near_i))
        visited_tree.add(chosen_idx)
        accepted = True

        if pc_grid_goal_reached(chosen_idx, goal_idx, goal_radius_idx):
            if edge_valid_idx(chosen_idx, goal_idx):
                nodes.append(DiagnosticNode(idx=goal_idx, parent=len(nodes) - 1))
                reached_goal = True

    return StepResult(
        planner="pc",
        iteration=iteration,
        goal_sampled=goal_sampled,
        q_rand_idx=q_rand_idx,
        random_target_valid=True,
        near_i=near_i,
        near_idx=near_idx,
        candidate_count=len(candidates),
        candidates=candidates,
        chosen_idx=chosen_idx,
        chosen_position=selection.candidate_position,
        chosen_score=selection.selected_score,
        initial_position=selection.initial_position,
        initial_score=selection.initial_score,
        marked_count=selection.marked_count_total,
        improvement_rounds=selection.improvement_rounds,
        improved=selection.improved,
        accepted=accepted,
        rejection_reason=rejection_reason,
        reached_goal=reached_goal,
        tree_nodes_after=len(nodes),
    )


def step_qc(
    *,
    iteration: int,
    nodes: list[DiagnosticNode],
    visited_tree: set[GridIndex],
    shape: Sequence[int],
    goal_idx: GridIndex,
    goal_sampled: bool,
    q_rand_idx: GridIndex,
    candidate_order_seed: int,
    selector_seed: int,
    is_valid_idx,
    edge_valid_idx,
    goal_sample_rate: float,
    goal_radius_idx: float,
    candidate_count: int,
    max_radius: int,
    quantum_iters: int,
    quantum_shots: int,
    quantum_use_ibm: bool,
    quantum_backend: str,
    target_weight: float,
    goal_weight: float,
    best_rounds: int,
    score_margin: float,
) -> StepResult:
    """Run one normal Grover-guided RRT iteration."""
    del goal_sample_rate

    if not is_valid_idx(q_rand_idx):
        return StepResult(
            planner="qc",
            iteration=iteration,
            goal_sampled=goal_sampled,
            q_rand_idx=q_rand_idx,
            random_target_valid=False,
            near_i=None,
            near_idx=None,
            candidate_count=0,
            candidates=[],
            chosen_idx=None,
            chosen_position=None,
            chosen_score=None,
            initial_position=None,
            initial_score=None,
            marked_count=0,
            improvement_rounds=0,
            improved=False,
            accepted=False,
            rejection_reason="invalid_random_target",
            reached_goal=False,
            tree_nodes_after=len(nodes),
        )

    near_i = qc_nearest_index_in_tree(nodes, q_rand_idx)
    near_idx = nodes[near_i].idx
    candidates = qc_local_candidate_set(
        center_idx=near_idx,
        shape=shape,
        is_valid_idx=is_valid_idx,
        edge_valid_idx=edge_valid_idx,
        max_candidates=candidate_count,
        max_radius=max_radius,
        excluded=visited_tree,
    )

    if not candidates:
        return StepResult(
            planner="qc",
            iteration=iteration,
            goal_sampled=goal_sampled,
            q_rand_idx=q_rand_idx,
            random_target_valid=True,
            near_i=near_i,
            near_idx=near_idx,
            candidate_count=0,
            candidates=[],
            chosen_idx=None,
            chosen_position=None,
            chosen_score=None,
            initial_position=None,
            initial_score=None,
            marked_count=0,
            improvement_rounds=0,
            improved=False,
            accepted=False,
            rejection_reason="empty_candidate_set",
            reached_goal=False,
            tree_nodes_after=len(nodes),
        )

    candidate_order_rng = np.random.default_rng(candidate_order_seed)
    order = candidate_order_rng.permutation(len(candidates))
    candidates = [candidates[int(i)] for i in order]

    selector_rng = np.random.default_rng(selector_seed)
    selection = quantum_select_grid_candidate(
        candidates=candidates,
        near_idx=near_idx,
        target_idx=q_rand_idx,
        goal_idx=goal_idx,
        rng=selector_rng,
        n_iters=quantum_iters,
        shots=quantum_shots,
        use_ibm=quantum_use_ibm,
        ibm_backend_name=quantum_backend,
        target_weight=target_weight,
        goal_weight=goal_weight,
        best_rounds=best_rounds,
        score_margin=score_margin,
    )

    chosen_idx = selection.candidate
    rejection_reason = None
    accepted = False
    reached_goal = False

    if chosen_idx in visited_tree:
        rejection_reason = "duplicate"
    elif not is_valid_idx(chosen_idx):
        rejection_reason = "invalid_chosen_state"
    elif not edge_valid_idx(near_idx, chosen_idx):
        rejection_reason = "invalid_chosen_edge"
    else:
        nodes.append(DiagnosticNode(idx=chosen_idx, parent=near_i))
        visited_tree.add(chosen_idx)
        accepted = True

        if qc_grid_goal_reached(chosen_idx, goal_idx, goal_radius_idx):
            if edge_valid_idx(chosen_idx, goal_idx):
                nodes.append(DiagnosticNode(idx=goal_idx, parent=len(nodes) - 1))
                reached_goal = True

    return StepResult(
        planner="qc",
        iteration=iteration,
        goal_sampled=goal_sampled,
        q_rand_idx=q_rand_idx,
        random_target_valid=True,
        near_i=near_i,
        near_idx=near_idx,
        candidate_count=len(candidates),
        candidates=candidates,
        chosen_idx=chosen_idx,
        chosen_position=selection.candidate_position,
        chosen_score=selection.selected_score,
        initial_position=selection.initial_position,
        initial_score=selection.initial_score,
        marked_count=selection.marked_count_total,
        improvement_rounds=selection.grover_rounds,
        improved=selection.improved,
        accepted=accepted,
        rejection_reason=rejection_reason,
        reached_goal=reached_goal,
        tree_nodes_after=len(nodes),
    )


def row_from_steps(pc: StepResult, qc: StepResult, goal_idx: GridIndex) -> dict:
    candidate_mismatch_pos = first_mismatch_position(pc.candidates, qc.candidates)
    return {
        "iteration": pc.iteration,
        "pc_goal_sampled": pc.goal_sampled,
        "qc_goal_sampled": qc.goal_sampled,
        "goal_sampled_equal": pc.goal_sampled == qc.goal_sampled,
        "pc_q_rand_idx": str(pc.q_rand_idx),
        "qc_q_rand_idx": str(qc.q_rand_idx),
        "q_rand_equal": pc.q_rand_idx == qc.q_rand_idx,
        "pc_random_target_valid": pc.random_target_valid,
        "qc_random_target_valid": qc.random_target_valid,
        "pc_near_i": pc.near_i,
        "qc_near_i": qc.near_i,
        "pc_near_idx": str(pc.near_idx),
        "qc_near_idx": str(qc.near_idx),
        "near_equal": pc.near_i == qc.near_i and pc.near_idx == qc.near_idx,
        "pc_candidate_count": pc.candidate_count,
        "qc_candidate_count": qc.candidate_count,
        "candidate_count_equal": pc.candidate_count == qc.candidate_count,
        "candidate_lists_equal": candidate_mismatch_pos is None,
        "candidate_sets_equal": candidate_sets_equal(pc.candidates, qc.candidates),
        "first_candidate_mismatch_pos": candidate_mismatch_pos,
        "pc_chosen_idx": str(pc.chosen_idx),
        "qc_chosen_idx": str(qc.chosen_idx),
        "selected_equal": pc.chosen_idx == qc.chosen_idx,
        "pc_chosen_position": pc.chosen_position,
        "qc_chosen_position": qc.chosen_position,
        "pc_chosen_score": pc.chosen_score,
        "qc_chosen_score": qc.chosen_score,
        "pc_initial_position": pc.initial_position,
        "qc_initial_position": qc.initial_position,
        "pc_initial_score": pc.initial_score,
        "qc_initial_score": qc.initial_score,
        "pc_marked_count": pc.marked_count,
        "qc_marked_count": qc.marked_count,
        "pc_improvement_rounds": pc.improvement_rounds,
        "qc_grover_rounds": qc.improvement_rounds,
        "pc_improved": pc.improved,
        "qc_improved": qc.improved,
        "pc_accepted": pc.accepted,
        "qc_accepted": qc.accepted,
        "accepted_equal": pc.accepted == qc.accepted,
        "pc_rejection_reason": pc.rejection_reason,
        "qc_rejection_reason": qc.rejection_reason,
        "pc_dist_chosen_to_goal": idx_distance(pc.chosen_idx, goal_idx),
        "qc_dist_chosen_to_goal": idx_distance(qc.chosen_idx, goal_idx),
        "pc_tree_nodes_after": pc.tree_nodes_after,
        "qc_tree_nodes_after": qc.tree_nodes_after,
        "tree_node_count_equal": pc.tree_nodes_after == qc.tree_nodes_after,
        "pc_reached_goal": pc.reached_goal,
        "qc_reached_goal": qc.reached_goal,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dof", type=int, default=6)
    parser.add_argument(
        "--joint-limits",
        type=str,
        default="-3.1416:3.1416,0.0:6.2832,0.0:6.2832,-3.1416:3.1416,-3.1416:3.1416,-3.1416:3.1416",
    )
    parser.add_argument("--bins-per-joint", type=str, default="73")
    parser.add_argument("--q-start", type=str, required=True)
    parser.add_argument("--q-goal", type=str, required=True)
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--goal-sample-rate", type=float, default=0.10)
    parser.add_argument("--goal-radius-idx", type=float, default=0.0)
    parser.add_argument("--edge-step", type=float, default=0.05)
    parser.add_argument("--candidate-count", type=int, default=512)
    parser.add_argument("--max-radius", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-weight", type=float, default=1.0)
    parser.add_argument("--goal-weight", type=float, default=1.0)
    parser.add_argument("--best-rounds", type=int, default=3)
    parser.add_argument("--score-margin", type=float, default=1e-9)
    parser.add_argument("--quantum-iters", type=int, default=1)
    parser.add_argument("--quantum-shots", type=int, default=128)
    parser.add_argument("--quantum-use-ibm", action="store_true")
    parser.add_argument("--quantum-backend", type=str, default="ibm_torino")
    parser.add_argument("--csv-out", type=str, default=None)
    parser.add_argument(
        "--stop-on-divergence",
        action="store_true",
        help="Stop at the first normal PC/QC selected-node divergence.",
    )
    args = parser.parse_args()

    joint_limits = parse_joint_limits(args.joint_limits, args.dof)
    bins_per_joint = parse_bins(args.bins_per_joint, args.dof)
    q_start = parse_vector(args.q_start, args.dof, "q-start")
    q_goal = parse_vector(args.q_goal, args.dof, "q-goal")
    bins = make_joint_bins(joint_limits, bins_per_joint)
    shape = tuple(len(b) for b in bins)

    planner_rng = np.random.default_rng(args.seed)

    rclpy.init()
    checker = MoveItCollisionChecker(
        group_name="arm",
        joint_names=[
            "j2n6s300_joint_1",
            "j2n6s300_joint_2",
            "j2n6s300_joint_3",
            "j2n6s300_joint_4",
            "j2n6s300_joint_5",
            "j2n6s300_joint_6",
        ],
    )

    try:
        is_valid_idx = make_grid_validity_checker(bins, checker.is_state_valid)
        edge_valid_idx = make_grid_edge_checker(bins, checker.is_state_valid, args.edge_step)

        start_idx_raw = q_to_grid(q_start, bins)
        goal_idx_raw = q_to_grid(q_goal, bins)
        start_idx = nearest_valid_grid_index(start_idx_raw, shape, is_valid_idx, max_radius=3)
        goal_idx = nearest_valid_grid_index(goal_idx_raw, shape, is_valid_idx, max_radius=3)

        if start_idx is None:
            raise ValueError("No valid grid state found near start")
        if goal_idx is None:
            raise ValueError("No valid grid state found near goal")

        pc_nodes: list[DiagnosticNode] = [DiagnosticNode(idx=start_idx, parent=None)]
        qc_nodes: list[DiagnosticNode] = [DiagnosticNode(idx=start_idx, parent=None)]
        pc_visited_tree = {start_idx}
        qc_visited_tree = {start_idx}
        rows: list[dict] = []

        first_divergence_iteration = None
        first_divergence_reason = None
        pc_reached_goal = False
        qc_reached_goal = False

        for it in range(1, args.max_iters + 1):
            goal_sampled = bool(planner_rng.random() < args.goal_sample_rate)
            if goal_sampled:
                q_rand_idx = goal_idx
            else:
                q_rand_idx = sample_random_grid_index_local(shape, planner_rng)

            candidate_order_seed = iteration_stream_seed(args.seed, it, stream=1)
            selector_seed = iteration_stream_seed(args.seed, it, stream=2)

            pc = step_pc(
                iteration=it,
                nodes=pc_nodes,
                visited_tree=pc_visited_tree,
                shape=shape,
                goal_idx=goal_idx,
                goal_sampled=goal_sampled,
                q_rand_idx=q_rand_idx,
                candidate_order_seed=candidate_order_seed,
                selector_seed=selector_seed,
                is_valid_idx=is_valid_idx,
                edge_valid_idx=edge_valid_idx,
                goal_sample_rate=args.goal_sample_rate,
                goal_radius_idx=args.goal_radius_idx,
                candidate_count=args.candidate_count,
                max_radius=args.max_radius,
                target_weight=args.target_weight,
                goal_weight=args.goal_weight,
                best_rounds=args.best_rounds,
                score_margin=args.score_margin,
            )
            qc = step_qc(
                iteration=it,
                nodes=qc_nodes,
                visited_tree=qc_visited_tree,
                shape=shape,
                goal_idx=goal_idx,
                goal_sampled=goal_sampled,
                q_rand_idx=q_rand_idx,
                candidate_order_seed=candidate_order_seed,
                selector_seed=selector_seed,
                is_valid_idx=is_valid_idx,
                edge_valid_idx=edge_valid_idx,
                goal_sample_rate=args.goal_sample_rate,
                goal_radius_idx=args.goal_radius_idx,
                candidate_count=args.candidate_count,
                max_radius=args.max_radius,
                quantum_iters=args.quantum_iters,
                quantum_shots=args.quantum_shots,
                quantum_use_ibm=args.quantum_use_ibm,
                quantum_backend=args.quantum_backend,
                target_weight=args.target_weight,
                goal_weight=args.goal_weight,
                best_rounds=args.best_rounds,
                score_margin=args.score_margin,
            )

            row = row_from_steps(pc, qc, goal_idx)
            rows.append(row)

            if first_divergence_iteration is None:
                if not row["q_rand_equal"]:
                    first_divergence_iteration = it
                    first_divergence_reason = "random target differs"
                elif not row["near_equal"]:
                    first_divergence_iteration = it
                    first_divergence_reason = "nearest tree node differs"
                elif not row["candidate_sets_equal"]:
                    first_divergence_iteration = it
                    first_divergence_reason = "candidate set differs"
                elif not row["selected_equal"]:
                    first_divergence_iteration = it
                    first_divergence_reason = "selected candidate differs"
                elif not row["accepted_equal"]:
                    first_divergence_iteration = it
                    first_divergence_reason = "accept/reject result differs"

            pc_reached_goal = pc.reached_goal
            qc_reached_goal = qc.reached_goal

            if args.stop_on_divergence and first_divergence_iteration is not None:
                break

            if pc_reached_goal or qc_reached_goal:
                break

        if args.csv_out:
            write_rows(args.csv_out, rows)

        print("PC/QC normal-tree divergence diagnostic")
        print(f"dof:                         {args.dof}")
        print(f"bins per joint:              {bins_per_joint}")
        print(f"total grid states:           {total_grid_states(bins_per_joint)}")
        print(f"q_start:                     {q_start}")
        print(f"q_goal:                      {q_goal}")
        print(f"start_idx_raw:               {start_idx_raw}")
        print(f"goal_idx_raw:                {goal_idx_raw}")
        print(f"start_idx:                   {start_idx}")
        print(f"goal_idx:                    {goal_idx}")
        print(f"iterations checked:          {len(rows)}")
        print(f"pc tree nodes:               {len(pc_nodes)}")
        print(f"qc tree nodes:               {len(qc_nodes)}")
        print(f"pc reached goal:             {pc_reached_goal}")
        print(f"qc reached goal:             {qc_reached_goal}")
        print(f"quantum iters:               {args.quantum_iters}")
        print(f"quantum shots:               {args.quantum_shots}")
        if args.csv_out:
            print(f"csv out:                     {args.csv_out}")

        if first_divergence_iteration is None:
            print("RESULT: PASS - normal PC and QC produced the same selected nodes for all checked iterations.")
        else:
            print("RESULT: DIVERGED")
            print(f"first divergence iteration:  {first_divergence_iteration}")
            print(f"first divergence reason:     {first_divergence_reason}")
            row = rows[first_divergence_iteration - 1]
            print(f"pc selected:                 {row['pc_chosen_idx']}")
            print(f"qc selected:                 {row['qc_chosen_idx']}")
            print(f"pc selected score:           {row['pc_chosen_score']}")
            print(f"qc selected score:           {row['qc_chosen_score']}")
            print(f"pc dist selected to goal:    {row['pc_dist_chosen_to_goal']}")
            print(f"qc dist selected to goal:    {row['qc_dist_chosen_to_goal']}")

    finally:
        checker.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
