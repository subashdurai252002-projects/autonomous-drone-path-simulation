from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import csv
import random
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

Coord = Tuple[int, int]  # (x, y)


@dataclass
class Scenario:
    name: str
    width: int
    height: int
    obstacle_ratio: float
    seed: int
    start: Coord
    goal: Coord


def now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def make_grid(width: int, height: int, obstacle_ratio: float, seed: int) -> np.ndarray:
    """
    Create a grid map:
    0 = free cell
    1 = obstacle
    """
    rng = random.Random(seed)
    grid = np.zeros((height, width), dtype=np.uint8)
    n_cells = width * height
    n_obs = int(n_cells * obstacle_ratio)

    # Place obstacles randomly
    for _ in range(n_obs):
        x = rng.randrange(0, width)
        y = rng.randrange(0, height)
        grid[y, x] = 1
    return grid


def ensure_free(grid: np.ndarray, coord: Coord) -> Coord:
    """
    If start/goal falls on an obstacle, move it to the nearest free cell (simple search).
    """
    x0, y0 = coord
    h, w = grid.shape

    if 0 <= x0 < w and 0 <= y0 < h and grid[y0, x0] == 0:
        return coord

    # Expand search radius until we find a free cell
    for r in range(1, max(w, h)):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                x = x0 + dx
                y = y0 + dy
                if 0 <= x < w and 0 <= y < h and grid[y, x] == 0:
                    return (x, y)

    # Worst-case fallback (should never happen unless grid is all obstacles)
    return (0, 0)


def path_length(path: Optional[List[Coord]]) -> float:
    if not path or len(path) < 2:
        return 0.0
    # grid moves are unit steps
    return float(len(path) - 1)


def save_csv_row(csv_path: str, row: Dict) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()
    with open(path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def plot_grid_path(
    grid: np.ndarray,
    start: Coord,
    goal: Coord,
    path: Optional[List[Coord]],
    title: str,
    out_path: Path,
) -> None:
    """
    Saves the plot AND displays it interactively (like OpenCV waitKey behavior).
    Press any key (or click) to continue to the next scenario.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 6))
    plt.imshow(grid, origin="lower")  # obstacles show as colored cells

    # Plot path
    if path and len(path) > 0:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        plt.plot(xs, ys, linewidth=2)

    # Mark start/goal
    plt.scatter([start[0]], [start[1]], s=120, marker="o", label="Start")
    plt.scatter([goal[0]], [goal[1]], s=120, marker="X", label="Goal")

    plt.title(title)
    plt.legend(loc="upper right")
    plt.tight_layout()

    # Save result image (for GitHub proof)
    plt.savefig(out_path, dpi=150)

    # ✅ SHOW automatically (interview-friendly)
    plt.show(block=False)
    plt.waitforbuttonpress()  # waits for key press OR mouse click
    plt.close()  # close this window before next scenario
