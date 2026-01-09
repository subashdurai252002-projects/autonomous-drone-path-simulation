from pathlib import Path

from planner_astar import astar
from utils import (
    Scenario,
    ensure_free,
    make_grid,
    now_iso,
    path_length,
    plot_grid_path,
    save_csv_row,
)


def run_scenario(sc: Scenario, outputs_dir: Path, csv_path: Path) -> None:
    grid = make_grid(sc.width, sc.height, sc.obstacle_ratio, sc.seed)
    start = ensure_free(grid, sc.start)
    goal = ensure_free(grid, sc.goal)

    path, expanded, success = astar(grid, start, goal)

    title = f"{sc.name} | success={success} | expanded={expanded} | length={path_length(path):.1f}"
    out_path = outputs_dir / f"{sc.name}_path.png"

    # ✅ This will SAVE + SHOW (one by one)
    plot_grid_path(grid, start, goal, path, title=title, out_path=out_path)

    save_csv_row(str(csv_path), {
        "timestamp": now_iso(),
        "scenario": sc.name,
        "width": sc.width,
        "height": sc.height,
        "obstacle_ratio": sc.obstacle_ratio,
        "seed": sc.seed,
        "start": str(start),
        "goal": str(goal),
        "success": success,
        "expanded_nodes": expanded,
        "path_length": path_length(path),
    })


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = outputs_dir / "results.csv"

    print("Running Autonomous Drone Path Simulation (A* on grid maps)...")
    print(f"Outputs folder: {outputs_dir}")
    print(f"CSV log: {csv_path}")

    scenarios = [
        Scenario(name="easy",   width=40, height=30, obstacle_ratio=0.10, seed=1, start=(2, 2), goal=(35, 25)),
        Scenario(name="medium", width=60, height=40, obstacle_ratio=0.15, seed=2, start=(2, 2), goal=(55, 35)),
        Scenario(name="hard",   width=80, height=50, obstacle_ratio=0.22, seed=3, start=(2, 2), goal=(75, 45)),
    ]

    for sc in scenarios:
        run_scenario(sc, outputs_dir, csv_path)

    print("Done. Saved outputs in /outputs")


if __name__ == "__main__":
    main()
