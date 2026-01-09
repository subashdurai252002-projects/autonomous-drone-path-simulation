from __future__ import annotations

from typing import Dict, List, Tuple, Optional
import heapq
import numpy as np

from utils import Coord


def heuristic(a: Coord, b: Coord) -> int:
    # Manhattan distance for 4-neighbor grid
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(grid: np.ndarray, node: Coord) -> List[Coord]:
    x, y = node
    h, w = grid.shape
    cand = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    out = []
    for nx, ny in cand:
        if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == 0:
            out.append((nx, ny))
    return out


def reconstruct(came_from: Dict[Coord, Coord], current: Coord) -> List[Coord]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar(grid: np.ndarray, start: Coord, goal: Coord) -> Tuple[Optional[List[Coord]], int, bool]:
    """
    Returns:
      path (list of coords) or None,
      expanded_nodes (int),
      success (bool)
    """
    open_heap = []
    heapq.heappush(open_heap, (0, start))

    came_from: Dict[Coord, Coord] = {}
    g_score: Dict[Coord, float] = {start: 0.0}

    expanded = 0
    visited = set()

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in visited:
            continue
        visited.add(current)
        expanded += 1

        if current == goal:
            return reconstruct(came_from, current), expanded, True

        for nb in neighbors(grid, current):
            tentative = g_score[current] + 1.0
            if nb not in g_score or tentative < g_score[nb]:
                came_from[nb] = current
                g_score[nb] = tentative
                f = tentative + heuristic(nb, goal)
                heapq.heappush(open_heap, (f, nb))

    return None, expanded, False
