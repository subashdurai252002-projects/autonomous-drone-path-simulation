# src/experiment_sweep.py
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt

from utils import Scenario, save_csv_row, now_iso
from planner_astar import run_astar_scenario


def plot_and_save(grid, start, goal, path, title: str, out_path: Path) -> None:
    plt.figure()
    plt.imshow(grid, origin="upper")
    sx, sy = start
    gx, gy = goal

    plt.scatter([sx], [sy], marker="o")
    plt.scatter([gx], [gy], marker="x")

    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        plt.plot(xs, ys)

    plt.title(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    csv_path = str(out_dir / "results.csv")

    scenarios = [
        Scenario("easy",   40, 30, 0.10, 1, (2, 2), (35, 25)),
        Scenario("medium", 60, 45, 0.18, 2, (2, 2), (55, 40)),
        Scenario("hard",   80, 60, 0.25, 3, (2, 2), (75, 55)),
    ]

    print("Running scenario sweep...")
    for s in scenarios:
        r = run_astar_scenario(s)

        title = f"{r['scenario']} | success={r['success']} | expanded={r['expanded_nodes']} | length={r['path_length']}"
        plot_and_save(
            r["grid"], r["start"], r["goal"], r["path"],
            title=title,
            out_path=out_dir / f"{r['scenario']}_path.png"
        )

        save_csv_row(csv_path, {
            "timestamp": now_iso(),
            "scenario": r["scenario"],
            "width": r["width"],
            "height": r["height"],
            "obstacle_ratio": r["obstacle_ratio"],
            "seed": r["seed"],
            "start": str(r["start"]),
            "goal": str(r["goal"]),
            "success": r["success"],
            "expanded_nodes": r["expanded_nodes"],
            "path_length": r["path_length"],
        })

        print(f"{r['scenario']}: success={r['success']}, expanded={r['expanded_nodes']}, length={r['path_length']}")

    print(f"\nSaved plots + CSV to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
