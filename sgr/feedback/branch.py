"""Direct scene group helper imported by the sealed policy interface."""


def cohort(tasks, first=1290000, rounds=4):
    if len(tasks) != 50 or len(set(tasks)) != 50:
        raise ValueError("Expected RoboTwin 50")
    return [
        {
            "task": task,
            "start": start,
            "split": "branch",
            "language": "unseen",
            "transfer": False,
        }
        for start in range(first, first + 100 * rounds, 100)
        for task in tasks
    ]
