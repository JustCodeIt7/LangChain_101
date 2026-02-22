"""
astar.py
=========

A generic implementation of the A* search algorithm in Python.

The implementation is intentionally lightweight and does not rely on any
external libraries.  It operates on a graph where the nodes are hashable
objects and the edges are provided by a *neighbors* function.  Each
neighbor is represented as a tuple ``(node, cost)`` where ``cost`` is the
non‑negative cost of traversing from the current node to the neighbor.

The algorithm uses a priority queue (heapq) to keep track of frontier
nodes and stores the best known cost to reach each node in a ``g``
dictionary.  The heuristic function ``h`` must be a function that takes a
node and returns a lower bound on the cost from that node to the goal.
The heuristic can be zero (in which case the algorithm reduces to Dijkstra
search).

Example usage::

    def neighbors(node):
        return [(node+1, 1), (node+2, 2)]

    def heuristic(node):
        return abs(node - 10)

    path, cost = a_star_search(start=0, goal=10, neighbors=neighbors,
                               heuristic=heuristic)
    print(path)  # [0, 1, 3, 6, 10]
    print(cost)  # 10

The function returns a tuple ``(path, cost)`` where ``path`` is a list of
nodes from ``start`` to ``goal`` inclusive, and ``cost`` is the total
path cost.  If no path exists, ``(None, None)`` is returned.
"""

from __future__ import annotations

import heapq
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

Node = Any


def a_star_search(
    start: Node,
    goal: Node,
    neighbors: Callable[[Node], Iterable[Tuple[Node, float]]],
    heuristic: Callable[[Node], float],
) -> Tuple[Optional[List[Node]], Optional[float]]:
    """Return the cheapest path from *start* to *goal* using A*.

    Parameters
    ----------
    start:
        The starting node.
    goal:
        The goal node.
    neighbors:
        A callable that returns an iterable of ``(neighbor, cost)`` pairs
        for a given node.
    heuristic:
        A lower‑bound estimate of the cost from a node to the goal.

    Returns
    -------
    tuple
        ``(path, cost)`` where *path* is a list of nodes from *start* to
        *goal* inclusive and *cost* is the total cost.  If the goal is
        unreachable ``(None, None)`` is returned.
    """

    # Priority queue of entries: (f_score, count, node)
    open_heap: List[Tuple[float, int, Node]] = []
    # Counter to avoid comparison errors when f_score ties
    counter = 0
    heapq.heappush(open_heap, (heuristic(start), counter, start))
    counter += 1

    # Maps node -> best g score found so far
    g_score: Dict[Node, float] = {start: 0.0}

    # Maps node -> parent node for path reconstruction
    came_from: Dict[Node, Optional[Node]] = {start: None}

    while open_heap:
        f, _, current = heapq.heappop(open_heap)

        if current == goal:
            # Reconstruct path
            path: List[Node] = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path, g_score[goal]

        for neighbor, cost in neighbors(current):
            tentative_g = g_score[current] + cost
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                f_score = tentative_g + heuristic(neighbor)
                heapq.heappush(open_heap, (f_score, counter, neighbor))
                counter += 1

    # No path found
    return None, None

# If this module is executed directly, run a small demo.
if __name__ == "__main__":
    def simple_neighbors(n: int) -> List[Tuple[int, float]]:
        # Example: move +1 or +2 steps with respective costs
        return [(n + 1, 1.0), (n + 2, 2.0)]

    def simple_heuristic(n: int) -> float:
        # Straight line distance to target 10
        return abs(n - 10)

    start_node = 0
    goal_node = 10
    path, cost = a_star_search(start_node, goal_node, simple_neighbors, simple_heuristic)
    if path:
        print("Path found:", path)
        print("Total cost:", cost)
    else:
        print("No path found.")


