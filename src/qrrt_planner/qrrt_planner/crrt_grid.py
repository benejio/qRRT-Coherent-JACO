"""
crrt_grid.py

Summary:
    Implements Classical RRT on a discretized joint-space grid.

    Each grid index represents one possible robot joint configuration.
    The planner grows a tree from the start grid state toward randomly
    sampled target grid states. At each expansion, it finds the nearest
    existing tree node, builds a local set of valid local candidates,
    scores those candidates using the same target-plus-goal local score as the
    Grover-guided selector, and samples uniformly from the improving candidate
    set. This planner is used as the main classical comparison against the
    Grover-guided grid-RRT planner.

Main concepts:
    GridIndex:
        A tuple of integer bin indices, one per robot joint.

    GridNode:
        A node in the RRT tree. Stores the grid index and parent pointer.

    local_candidate_set:
        Finds valid box-neighborhood grid states near a tree node.

    choose_matched_classical_candidate:
        Scores candidates using the matched target-plus-goal score and samples
        uniformly from the improving candidates retained by the classical
        selector. If no improving candidate is available, the selector falls
        back according to the planner's fallback rule.
        
    crrt_grid:
        Runs the full classical grid-RRT planning loop.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qrrt_planner.grid_joint_space import (
    GridIndex,
    grid_box_neighbors,
    grid_random_box_neighbors,
    make_grid_edge_checker,
    make_grid_validity_checker,
    nearest_valid_grid_index,
    q_to_grid,
)
from qrrt_planner.grid_quantum_sampler import candidate_extension_score
from qrrt_planner.coherent_joint_score_selector import coherent_squared_distance_score

# Type alias for a function that checks whether a grid state is valid.
GridStateValidFn = Callable[[GridIndex], bool]

# Type alias for a function that checks whether an edge between two grid states is valid.
GridEdgeValidFn = Callable[[GridIndex, GridIndex], bool]


@dataclass
class GridNode:
    """
    One node in the RRT tree.

    Attributes:
        idx:
            Grid index for this robot configuration.
        parent:
            Index of this node's parent in the nodes list.
            The root node has parent=None.
    """
    idx: GridIndex
    parent: Optional[int] = None
    
@dataclass
class ClassicalSelectionResult:
    candidate: GridIndex
    candidate_position: int
    selected_score: float
    initial_position: int
    initial_score: float
    marked_count_total: int
    improvement_rounds: int
    improved: bool

def idx_distance(a: GridIndex, b: GridIndex) -> float:
    """
    Compute Euclidean distance between two grid indices.

    This distance is measured in grid-index space, not physical workspace.
    """
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def nearest_index_in_tree(nodes: List[GridNode], target: GridIndex) -> int:
    """
    Find the tree node closest to a target grid index.

    Args:
        nodes:
            Current RRT tree nodes.
        target:
            Target grid index.

    Returns:
        Integer index of the nearest node in the nodes list.
    """
    target_np = np.asarray(target, dtype=float)
    best_i = 0
    best_d = float(np.linalg.norm(np.asarray(nodes[0].idx, dtype=float) - target_np))

    for i in range(1, len(nodes)):
        d = float(np.linalg.norm(np.asarray(nodes[i].idx, dtype=float) - target_np))
        if d < best_d:
            best_d = d
            best_i = i

    return best_i


def reconstruct_grid_path(nodes: List[GridNode], goal_node_index: int) -> List[GridIndex]:
    """
    Reconstruct the final path by following parent links backward.

    Args:
        nodes:
            Full RRT tree.
        goal_node_index:
            Index of the final goal node.

    Returns:
        Ordered grid path from start to goal.
    """
    path: List[GridIndex] = []
    i = goal_node_index

    while i is not None:
        path.append(nodes[i].idx)
        i = nodes[i].parent

    path.reverse()
    return path


def grid_goal_reached(current: GridIndex, goal: GridIndex, goal_radius_idx: float) -> bool:
    """
    Check whether a grid index is close enough to the goal.

    Args:
        current:
            Current grid state.
        goal:
            Goal grid state.
        goal_radius_idx:
            Goal radius measured in grid-index distance.

    Returns:
        True if current is within goal_radius_idx of the goal.
    """
    return idx_distance(current, goal) <= goal_radius_idx


def sample_random_grid_index(
    shape: Sequence[int],
    rng: Optional[np.random.Generator] = None,
) -> GridIndex:
    """
    Uniformly sample a random grid index.

    When rng is provided, sampling uses that NumPy generator so planner-level
    randomness can be kept separate from selector-level randomness.
    """
    if rng is None:
        return tuple(random.randrange(shape[d]) for d in range(len(shape)))

    return tuple(int(rng.integers(0, shape[d])) for d in range(len(shape)))


def iteration_selector_seed(base_seed: int, iteration: int) -> int:
    """Return a deterministic per-iteration selector seed shared by PC and QC."""
    return int((int(base_seed) + 0x9E3779B9 * (iteration + 1)) % (2**32))


def local_candidate_set(
    center_idx: GridIndex,
    shape: Sequence[int],
    is_valid_idx: GridStateValidFn,
    edge_valid_idx: GridEdgeValidFn,
    max_candidates: int = 64,
    max_radius: int = 4,
    excluded: Optional[set[GridIndex]] = None,
    rng: Optional[np.random.Generator] = None,
    max_candidate_trials: Optional[int] = None,
) -> List[GridIndex]:
    """
    Build a local set of valid candidate states near a tree node.

    The search uses a Chebyshev/L-infinity box around center_idx. A candidate
    is kept only if:
        1. the candidate grid state is valid,
        2. the edge from center_idx to the candidate is valid,
        3. the candidate has not already been added to this candidate set.

    Args:
        center_idx:
            Grid state around which local candidates are generated.
        shape:
            Grid shape, usually bins per joint.
        is_valid_idx:
            Function that checks whether a grid state is collision-free.
        edge_valid_idx:
            Function that checks whether an edge between grid states is valid.
        max_candidates:
            Maximum number of candidates to return.
        max_radius:
            Chebyshev/L-infinity box radius in grid-index steps.
        rng:
            Random generator used to sample from the box neighborhood.
        max_candidate_trials:
            Maximum number of random box neighbors to test before returning.
            If omitted, a multiple of max_candidates is used.

    Returns:
        List of valid local candidate grid indices.
    """
    candidates: List[GridIndex] = []
    seen = set()
    excluded = excluded or set()

    if rng is None:
        rng = np.random.default_rng()

    if max_candidate_trials is None:
        # Draw more box offsets than the requested candidate count so invalid
        # states/edges can be skipped while still avoiding a full radius-4 scan.
        max_candidate_trials = max(max_candidates * 20, max_candidates + 512)

    for nbr in grid_random_box_neighbors(
        center_idx,
        shape,
        max_radius,
        rng=rng,
        max_neighbors=max_candidate_trials,
    ):
        if nbr in excluded:
            continue
        if nbr in seen:
            continue
        if not is_valid_idx(nbr):
            continue
        if not edge_valid_idx(center_idx, nbr):
            continue

        seen.add(nbr)
        candidates.append(nbr)

        if len(candidates) >= max_candidates:
            return candidates

    # Fallback: if random trials did not find enough usable candidates, scan
    # the box shell-by-shell to fill the remaining slots. Cached validity and
    # edge checks keep repeated checks cheap.
    if len(candidates) < max_candidates:
        for nbr in grid_box_neighbors(center_idx, shape, max_radius):
            if nbr in excluded:
                continue
            if nbr in seen:
                continue
            if not is_valid_idx(nbr):
                continue
            if not edge_valid_idx(center_idx, nbr):
                continue

            seen.add(nbr)
            candidates.append(nbr)

            if len(candidates) >= max_candidates:
                return candidates

    return candidates


def choose_matched_classical_candidate(
    candidates: Sequence[GridIndex],
    near_idx: GridIndex,
    target_idx: GridIndex,
    goal_idx: GridIndex,
    rng: np.random.Generator,
    target_weight: float = 1.0,
    goal_weight: float = 1.0,
    best_rounds: int = 3,
    score_margin: float = 1e-9,
    score_mode: str = "euclidean-progress",
) -> ClassicalSelectionResult:
    """
    Select one candidate using the same incumbent-improvement structure as the
    Grover-guided selector, but sample improving candidates classically.
    """
    if not candidates:
        raise ValueError("No candidates provided to choose_matched_classical_candidate")

    if best_rounds < 1:
        best_rounds = 1

    if score_mode == "euclidean-progress":
        scores = np.array([
            candidate_extension_score(
                candidate_idx=idx,
                near_idx=near_idx,
                target_idx=target_idx,
                goal_idx=goal_idx,
                target_weight=target_weight,
                goal_weight=goal_weight,
            )
            for idx in candidates
        ], dtype=float)
    elif score_mode == "squared-distance":
        scores = np.array([
            coherent_squared_distance_score(
                candidate_idx=idx,
                target_idx=target_idx,
                goal_idx=goal_idx,
                target_weight=int(round(target_weight)),
                goal_weight=int(round(goal_weight)),
            )
            for idx in candidates
        ], dtype=float)
    else:
        raise ValueError(
            "score_mode must be 'euclidean-progress' or 'squared-distance'"
        )

    incumbent_pos = int(rng.integers(0, len(candidates)))
    incumbent_score = float(scores[incumbent_pos])

    initial_pos = incumbent_pos
    initial_score = incumbent_score
    marked_count_total = 0
    improvement_rounds = 0
    improved = False

    for _ in range(best_rounds):
        marked_positions = [
            i for i, score in enumerate(scores)
            if float(score) > incumbent_score + score_margin
        ]
        marked_count_total += len(marked_positions)

        if not marked_positions:
            break

        improvement_rounds += 1

        # Classical analogue of sampling from the oracle-marked improving set.
        measured_pos = int(rng.choice(marked_positions))
        measured_score = float(scores[measured_pos])

        if measured_score > incumbent_score + score_margin:
            incumbent_pos = measured_pos
            incumbent_score = measured_score
            improved = True
        else:
            break

    return ClassicalSelectionResult(
        candidate=candidates[incumbent_pos],
        candidate_position=incumbent_pos,
        selected_score=float(incumbent_score),
        initial_position=initial_pos,
        initial_score=float(initial_score),
        marked_count_total=int(marked_count_total),
        improvement_rounds=int(improvement_rounds),
        improved=bool(improved),
    )
    

def crrt_grid(
    q_start: Sequence[float],
    q_goal: Sequence[float],
    bins: Sequence[np.ndarray],
    state_valid_fn,
    max_iters: int = 5000,
    goal_sample_rate: float = 0.10,
    goal_radius_idx: float = 0.0,
    edge_step: float = 0.05,
    candidate_count: int = 64,
    candidate_radius: int = 4,
    rng_seed: int = 0,
    debug: bool = False,
    target_weight: float = 1.0,
    goal_weight: float = 1.0,
    best_rounds: int = 3,
    score_margin: float = 1e-9,
    score_mode: str = "euclidean-progress",
):
    """
    Run classical RRT over a discretized joint-space grid.

    Args:
        q_start:
            Continuous start joint configuration.
        q_goal:
            Continuous goal joint configuration.
        bins:
            Discretized joint values for each joint.
        state_valid_fn:
            Function that checks whether a continuous joint state is valid.
        max_iters:
            Maximum number of RRT iterations.
        goal_sample_rate:
            Probability of sampling the goal instead of a random grid state.
        goal_radius_idx:
            Goal radius in grid-index distance.
        edge_step:
            Step size used for edge validity checking.
        candidate_count:
            Maximum number of local candidates considered per expansion.
        candidate_radius:
            Chebyshev/L-infinity box radius used for local candidate generation.
        target_weight:
            Weight for progress toward the sampled RRT target.
        goal_weight:
            Weight for progress toward the goal.
        best_rounds:
            Maximum number of incumbent-improvement rounds.
        score_margin:
            Minimum score improvement required to update the incumbent.
        score_mode:
            "euclidean-progress" uses the original distance-reduction score.
            "squared-distance" uses the quantum-friendly matched score used by
            the coherent joint-data selector.
        rng_seed:
            Random seed for reproducible runs.
        debug:
            If True, store per-iteration trace information.

    Returns:
        Tuple:
            path:
                List of grid indices from start to goal, or None on failure.
            stats:
                Dictionary of planner metrics.
    """
    # Planner RNG controls only planner-level randomness: goal sampling,
    # random targets, and candidate database ordering. Selector randomness is
    # seeded per iteration below so it cannot desynchronize future planner steps.
    rng = np.random.default_rng(rng_seed)
    random.seed(rng_seed)

    shape = tuple(len(b) for b in bins)
    start_idx_raw = q_to_grid(q_start, bins)
    goal_idx_raw = q_to_grid(q_goal, bins)

    # Create grid-level validity and edge-checking functions from the continuous
    # MoveIt collision checker.
    is_valid_idx = make_grid_validity_checker(bins, state_valid_fn)
    edge_valid_idx = make_grid_edge_checker(bins, state_valid_fn, edge_step)

    # Snap start and goal to nearby valid grid states.
    start_idx = nearest_valid_grid_index(start_idx_raw, shape, is_valid_idx, max_radius=3)
    goal_idx = nearest_valid_grid_index(goal_idx_raw, shape, is_valid_idx, max_radius=3)

    if start_idx is None:
        raise ValueError("No valid grid state found near start")
    if goal_idx is None:
        raise ValueError("No valid grid state found near goal")

    # Initialize RRT tree with the start node.
    nodes: List[GridNode] = [GridNode(idx=start_idx, parent=None)]
    visited_tree = {start_idx}

    # Metrics collected for reporting and CSV output.
    stats: Dict[str, object] = {
        "planner_type": f"crrt_{score_mode}",
        "score_mode": score_mode,
        "success": False,
        "iterations": 0,
        "nodes": 1,
        "start_idx_raw": start_idx_raw,
        "goal_idx_raw": goal_idx_raw,
        "start_idx": start_idx,
        "goal_idx": goal_idx,
        "classical_calls": 0,
        "classical_successful_extensions": 0,
        "invalid_random_targets": 0,
        "empty_candidate_sets": 0,
        "goal_sample_hits": 0,
        "duplicate_rejections": 0,
        "invalid_chosen_state_rejections": 0,
        "invalid_chosen_edge_rejections": 0,
        "candidate_count_total": 0,
        "candidate_count_nonempty_iters": 0,
        "selected_score_total": 0.0,
        "path_waypoints": None,
        "trace": [] if debug else None,
        "initial_score_total": 0.0,
        "marked_set_size_total": 0,
        "improvement_rounds_total": 0,
        "classical_improvements": 0,
        "candidate_radius": candidate_radius,
    }

    for it in range(max_iters):
        stats["iterations"] = it + 1

        # With probability goal_sample_rate, sample the goal directly.
        # Otherwise sample a random grid state.
        goal_sampled = bool(rng.random() < goal_sample_rate)

        if goal_sampled:
            q_rand_idx = goal_idx
            stats["goal_sample_hits"] = int(stats["goal_sample_hits"]) + 1
        else:
            q_rand_idx = sample_random_grid_index(shape, rng=rng)

        # Reject sampled targets that are invalid.
        if not is_valid_idx(q_rand_idx):
            stats["invalid_random_targets"] = int(stats["invalid_random_targets"]) + 1
            if debug:
                stats["trace"].append({
                    "iteration": it + 1,
                    "goal_sampled": goal_sampled,
                    "candidate_count": 0,
                    "chosen_idx": None,
                    "chosen_score": None,
                    "accepted": False,
                    "rejection_reason": "invalid_random_target",
                    "tree_nodes": len(nodes),
                    "initial_score": None,
                    "improvement_rounds": 0,
                    "marked_count": 0,
                    "improved": False,
                })
            continue

        # Find nearest existing tree node to the sampled target.
        i_near = nearest_index_in_tree(nodes, q_rand_idx)
        idx_near = nodes[i_near].idx

        # Build valid local candidate states around the nearest tree node.
        candidates = local_candidate_set(
            center_idx=idx_near,
            shape=shape,
            is_valid_idx=is_valid_idx,
            edge_valid_idx=edge_valid_idx,
            max_candidates=candidate_count,
            max_radius=candidate_radius,
            excluded=visited_tree,
            rng=rng,
        )
        stats["candidate_count_total"] = int(stats["candidate_count_total"]) + len(candidates)

        if not candidates:
            stats["empty_candidate_sets"] = int(stats["empty_candidate_sets"]) + 1
            if debug:
                stats["trace"].append({
                    "iteration": it + 1,
                    "goal_sampled": goal_sampled,
                    "candidate_count": 0,
                    "chosen_idx": None,
                    "chosen_score": None,
                    "accepted": False,
                    "rejection_reason": "empty_candidate_set",
                    "tree_nodes": len(nodes),
                    "initial_score": None,
                    "improvement_rounds": 0,
                    "marked_count": 0,
                    "improved": False,
                })
            continue

        stats["candidate_count_nonempty_iters"] = int(stats["candidate_count_nonempty_iters"]) + 1
        stats["classical_calls"] = int(stats["classical_calls"]) + 1
        
        order = rng.permutation(len(candidates))
        candidates = [candidates[int(i)] for i in order]

        selector_rng = np.random.default_rng(iteration_selector_seed(rng_seed, it))
        selection = choose_matched_classical_candidate(
            candidates=candidates,
            near_idx=idx_near,
            target_idx=q_rand_idx,
            goal_idx=goal_idx,
            rng=selector_rng,
            target_weight=target_weight,
            goal_weight=goal_weight,
            best_rounds=best_rounds,
            score_margin=score_margin,
            score_mode=score_mode,
        )

        idx_new = selection.candidate
        chosen_score = selection.selected_score

        stats["selected_score_total"] = (
            float(stats["selected_score_total"]) + selection.selected_score
        )
        stats["initial_score_total"] = (
            float(stats["initial_score_total"]) + selection.initial_score
        )
        stats["marked_set_size_total"] = (
            int(stats["marked_set_size_total"]) + selection.marked_count_total
        )
        stats["improvement_rounds_total"] = (
            int(stats["improvement_rounds_total"]) + selection.improvement_rounds
        )
        if selection.improved:
            stats["classical_improvements"] = int(stats["classical_improvements"]) + 1

        rejection_reason = None
        accepted = False

        # Validate and add the selected candidate to the tree.
        if idx_new in visited_tree:
            stats["duplicate_rejections"] = int(stats["duplicate_rejections"]) + 1
            rejection_reason = "duplicate"
        elif not is_valid_idx(idx_new):
            stats["invalid_chosen_state_rejections"] = int(stats["invalid_chosen_state_rejections"]) + 1
            rejection_reason = "invalid_chosen_state"
        elif not edge_valid_idx(idx_near, idx_new):
            stats["invalid_chosen_edge_rejections"] = int(stats["invalid_chosen_edge_rejections"]) + 1
            rejection_reason = "invalid_chosen_edge"
        else:
            nodes.append(GridNode(idx=idx_new, parent=i_near))
            visited_tree.add(idx_new)
            stats["nodes"] = len(nodes)
            stats["classical_successful_extensions"] = int(stats["classical_successful_extensions"]) + 1
            accepted = True

            # If the new node reaches the goal and the final edge is valid,
            # append the goal and return the path.
            if grid_goal_reached(idx_new, goal_idx, goal_radius_idx):
                if edge_valid_idx(idx_new, goal_idx):
                    nodes.append(GridNode(idx=goal_idx, parent=len(nodes) - 1))
                    stats["nodes"] = len(nodes)
                    stats["success"] = True
                    path = reconstruct_grid_path(nodes, len(nodes) - 1)
                    stats["path_waypoints"] = len(path)

                    if debug:
                        stats["trace"].append({
                            "iteration": it + 1,
                            "goal_sampled": goal_sampled,
                            "candidate_count": len(candidates),
                            "chosen_idx": idx_new,
                            "chosen_score": chosen_score,
                            "accepted": True,
                            "rejection_reason": None,
                            "tree_nodes": len(nodes),
                            "initial_score": selection.initial_score,
                            "improvement_rounds": selection.improvement_rounds,
                            "marked_count": selection.marked_count_total,
                            "improved": selection.improved,
                        })

                    return path, stats

        if debug:
            stats["trace"].append({
                "iteration": it + 1,
                "goal_sampled": goal_sampled,
                "candidate_count": len(candidates),
                "chosen_idx": idx_new,
                "chosen_score": chosen_score,
                "accepted": accepted,
                "rejection_reason": rejection_reason,
                "tree_nodes": len(nodes),
                "initial_score": selection.initial_score,
                "improvement_rounds": selection.improvement_rounds,
                "marked_count": selection.marked_count_total,
                "improved": selection.improved,
            })

    # If max_iters is reached without reaching the goal, report failure.
    return None, stats
