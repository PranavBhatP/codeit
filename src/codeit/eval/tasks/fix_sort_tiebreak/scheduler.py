from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    name: str
    priority: int
    created_at: int


def schedule_tasks(jobs: list[Job]) -> list[Job]:
    """Return jobs ordered by highest priority first, then earliest created_at."""
    return sorted(jobs, key=lambda j: (j.priority, j.created_at), reverse=True)
