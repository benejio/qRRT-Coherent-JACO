"""
compare_pc_qc_goal_closest.py

Summary:
    Diagnostic runner for comparing the classical and quantum planner setup
    before the selector is allowed to make the two runs diverge.

    This script uses one shared deterministic planning loop. At each RRT
    expansion it:
        1. samples one target,
        2. finds the nearest tree node using the classical helper and the
           quantum helper,
        3. builds the local candidate set using the classical helper and the
           quantum helper,
        4. selects the candidate closest to the goal from each list, and
        5. verifies that the selected grid point is identical point-for-point.

    It does not call the Grover sampler. The purpose is to answer:
        "Are PC and QC seeing the same setup before quantum sampling?"

    If this script reports all matches, then differences between the normal
    cRRT and qRRT runs are coming from the selector behavior and the resulting
    tree divergence, not from different collision checking, nearest-node logic,
    candidate generation, or goal-distance calculation.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import rclpy

from qrrt_planner.crrt_grid import (
    grid_goal_reached as pc_grid_goal_reached,
    local_candidate_set as pc_local_candidate_set,
    nearest_index_in_tree as pc_nearest_index_in_tree,
    sample_random_grid_index,
)
from qrrt_planner.grid_joint_space import (
    GridIndex,
    grid_to_q,
    make_grid_edge_checker,
    make_grid_validity_checker,
    make_joint_bins,
    nearest_valid_grid_index,
    q_to_grid,
    total_grid_states,
)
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


def parse_vector(text: str, dof: int, name: str) -> np.ndarray:
    """Parse a comma-separated joint vector from the command line."""
    vals = [float(x.strip()) for x in text.split(",")]
    if len(vals) != dof:
        raise ValueError(f"{name} must have {dof} values")
    return np.array(vals, dtype=float)


def parse_joint_limits(text: str, dof: int):
    """
    Parse joint limits from the command line.

    Supports either one shared lo:hi pair or one lo:hi pair per joint.
    """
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
    """Parse the number of discretization bins per joint."""
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) == 1:
        return parts * dof

    if len(parts) != dof:
        raise ValueError("bins-per-joint must have either 1 value or one per joint")

    return parts


def idx_distance(a: GridIndex, b: GridIndex) -> float:
    """Euclidean distance in grid-index space."""
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def choose_closest_to_goal(candidates: Sequence[GridIndex], goal_idx: GridIndex) -> GridIndex:
    """
    Deterministically choose the candidate closest to the goal.

    Ties are broken lexicographically by the grid-index tuple so the result is
    reproducible and independent of list order.
    """
    if not candidates:
        raise ValueError("No candidates provided")

    return min(candidates, key=lambda idx: (idx_distance(idx, goal_idx), tuple(idx)))


def first_mismatch_position(a: Sequence[GridIndex], b: Sequence[GridIndex]) -> Optional[int]:
    """Return the first list position where two candidate lists differ."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def write_rows(csv_path: str, rows: list[dict]) -> None:
    """Write diagnostic rows to a CSV file."""
    if not rows:
        return

    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run the point-for-point PC/QC setup diagnostic."""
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
    parser.add_argument("--csv-out", type=str, default=None)
    parser.add_argument(
        "--stop-on-mismatch",
        action="store_true",
        help="Stop at the first PC/QC mismatch instead of continuing.",
    )
    args = parser.parse_args()

    joint_limits = parse_joint_limits(args.joint_limits, args.dof)
    bins_per_joint = parse_bins(args.bins_per_joint, args.dof)
    q_start = parse_vector(args.q_start, args.dof, "q-start")
    q_goal = parse_vector(args.q_goal, args.dof, "q-goal")
    bins = make_joint_bins(joint_limits, bins_per_joint)
    shape = tuple(len(b) for b in bins)

    random.seed(args.seed)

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

        nodes: list[DiagnosticNode] = [DiagnosticNode(idx=start_idx, parent=None)]
        visited_tree = {start_idx}
        rows: list[dict] = []

        checked_expansions = 0
        invalid_random_targets = 0
        empty_candidate_sets = 0
        nearest_mismatches = 0
        candidate_list_mismatches = 0
        closest_goal_mismatches = 0
        reached_goal = False

        for it in range(args.max_iters):
            goal_sampled = random.random() < args.goal_sample_rate
            q_rand_idx = goal_idx if goal_sampled else sample_random_grid_index(shape)

            if not is_valid_idx(q_rand_idx):
                invalid_random_targets += 1
                continue

            pc_near_i = pc_nearest_index_in_tree(nodes, q_rand_idx)
            qc_near_i = qc_nearest_index_in_tree(nodes, q_rand_idx)
            pc_near_idx = nodes[pc_near_i].idx
            qc_near_idx = nodes[qc_near_i].idx
            near_match = pc_near_i == qc_near_i and pc_near_idx == qc_near_idx
            if not near_match:
                nearest_mismatches += 1

            pc_candidates = pc_local_candidate_set(
                center_idx=pc_near_idx,
                shape=shape,
                is_valid_idx=is_valid_idx,
                edge_valid_idx=edge_valid_idx,
                max_candidates=args.candidate_count,
                max_radius=args.max_radius,
                excluded=visited_tree,
            )
            qc_candidates = qc_local_candidate_set(
                center_idx=qc_near_idx,
                shape=shape,
                is_valid_idx=is_valid_idx,
                edge_valid_idx=edge_valid_idx,
                max_candidates=args.candidate_count,
                max_radius=args.max_radius,
                excluded=visited_tree,
            )

            if not pc_candidates and not qc_candidates:
                empty_candidate_sets += 1
                continue

            checked_expansions += 1
            mismatch_pos = first_mismatch_position(pc_candidates, qc_candidates)
            candidate_lists_match = mismatch_pos is None
            if not candidate_lists_match:
                candidate_list_mismatches += 1

            pc_best_idx = None
            qc_best_idx = None
            pc_best_goal_distance = None
            qc_best_goal_distance = None
            best_match = False

            if pc_candidates:
                pc_best_idx = choose_closest_to_goal(pc_candidates, goal_idx)
                pc_best_goal_distance = idx_distance(pc_best_idx, goal_idx)
            if qc_candidates:
                qc_best_idx = choose_closest_to_goal(qc_candidates, goal_idx)
                qc_best_goal_distance = idx_distance(qc_best_idx, goal_idx)
            if pc_best_idx is not None and qc_best_idx is not None:
                best_match = pc_best_idx == qc_best_idx

            if not best_match:
                closest_goal_mismatches += 1

            row = {
                "iteration": it + 1,
                "goal_sampled": goal_sampled,
                "q_rand_idx": str(q_rand_idx),
                "pc_near_i": pc_near_i,
                "qc_near_i": qc_near_i,
                "pc_near_idx": str(pc_near_idx),
                "qc_near_idx": str(qc_near_idx),
                "near_match": near_match,
                "pc_candidate_count": len(pc_candidates),
                "qc_candidate_count": len(qc_candidates),
                "candidate_lists_match": candidate_lists_match,
                "first_candidate_mismatch_pos": mismatch_pos,
                "pc_best_idx": str(pc_best_idx),
                "qc_best_idx": str(qc_best_idx),
                "best_match": best_match,
                "pc_best_goal_distance": pc_best_goal_distance,
                "qc_best_goal_distance": qc_best_goal_distance,
                "tree_nodes_before_add": len(nodes),
            }
            rows.append(row)

            if args.stop_on_mismatch and (not near_match or not candidate_lists_match or not best_match):
                break

            # Advance one shared tree using the deterministic closest-to-goal
            # choice. This keeps future iterations comparable.
            if pc_best_idx is not None:
                if pc_best_idx not in visited_tree and edge_valid_idx(pc_near_idx, pc_best_idx):
                    nodes.append(DiagnosticNode(idx=pc_best_idx, parent=pc_near_i))
                    visited_tree.add(pc_best_idx)

                    pc_goal = pc_grid_goal_reached(pc_best_idx, goal_idx, args.goal_radius_idx)
                    qc_goal = qc_grid_goal_reached(qc_best_idx, goal_idx, args.goal_radius_idx)
                    if pc_goal and qc_goal and edge_valid_idx(pc_best_idx, goal_idx):
                        reached_goal = True
                        break

        if args.csv_out:
            write_rows(args.csv_out, rows)

        print("PC/QC closest-to-goal setup diagnostic")
        print(f"dof:                         {args.dof}")
        print(f"bins per joint:              {bins_per_joint}")
        print(f"total grid states:           {total_grid_states(bins_per_joint)}")
        print(f"q_start:                     {q_start}")
        print(f"q_goal:                      {q_goal}")
        print(f"start_idx_raw:               {start_idx_raw}")
        print(f"goal_idx_raw:                {goal_idx_raw}")
        print(f"start_idx:                   {start_idx}")
        print(f"goal_idx:                    {goal_idx}")
        print(f"checked expansions:          {checked_expansions}")
        print(f"tree nodes:                  {len(nodes)}")
        print(f"invalid random targets:      {invalid_random_targets}")
        print(f"empty candidate sets:        {empty_candidate_sets}")
        print(f"nearest mismatches:          {nearest_mismatches}")
        print(f"candidate-list mismatches:   {candidate_list_mismatches}")
        print(f"closest-goal mismatches:     {closest_goal_mismatches}")
        print(f"reached goal:                {reached_goal}")
        if args.csv_out:
            print(f"csv out:                     {args.csv_out}")

        if nearest_mismatches == 0 and candidate_list_mismatches == 0 and closest_goal_mismatches == 0:
            print("RESULT: PASS - PC and QC setup matched point-for-point.")
        else:
            print("RESULT: FAIL - inspect the CSV for the first mismatch.")

    finally:
        checker.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
