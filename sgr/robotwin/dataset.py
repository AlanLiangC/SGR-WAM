"""RoboTwin 2.0 demonstration index."""

import json


def entries(root, simulator, tasks, count, val):
    info = json.loads((root / "meta/info.json").read_text())
    names = sorted(
        p.stem for p in (simulator / "description/task_instruction").glob("*.json")
    )
    if (
        info["robot_type"],
        info["fps"],
        info["chunks_size"],
        info["total_episodes"],
    ) != ("aloha", 50, 1000, 550 * len(names)):
        raise ValueError("Expected the ALOHA RoboTwin 2.0 LeRobot release")
    if not 0 < count <= 550 - val or val < 1 or not set(tasks) <= set(names):
        raise ValueError("Invalid train or validation set")
    # The release assigns a block of 550 consecutive episodes to each task.
    import re

    checks = {}
    for task in tasks:
        spec = json.loads(
            (simulator / "description/task_instruction" / (task + ".json")).read_text()
        )
        checks[task] = [
            re.compile(
                "".join(
                    ".+?" if p.startswith("{") else re.escape(p)
                    for p in re.split(r"(\{[^}]+\})", t)
                ),
                re.I,
            )
            for t in spec["seen"]
        ]
    with (root / "meta/episodes.jsonl").open() as f:
        for i, line in enumerate(f):
            task = names[i // 550]
            if task not in tasks or count <= i % 550 < 550 - val:
                continue
            data = json.loads(line)
            if data["episode_index"] != i or not any(
                r.fullmatch(s) for s in data["tasks"] for r in checks[task]
            ):
                raise ValueError(f"Task block mismatch at episode {i}")
            yield dict(
                number=i,
                id=f"lerobot_{i:06d}",
                task=task,
                source="demo",
                split="train" if i % 550 < count else "val",
                size=data["length"],
                sentence=data["tasks"][0],
                file=f"lerobot_{i:06d}.npy",
            )
