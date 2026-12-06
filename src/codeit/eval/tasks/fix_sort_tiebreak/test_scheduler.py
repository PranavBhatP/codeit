from scheduler import Job, schedule_tasks


def test_highest_priority_first() -> None:
    jobs = [Job("low", 1, 10), Job("high", 5, 20), Job("mid", 3, 15)]
    assert [j.name for j in schedule_tasks(jobs)] == ["high", "mid", "low"]


def test_tiebreak_by_earliest_created_at() -> None:
    jobs = [
        Job("second", 5, 20),
        Job("first", 5, 10),
        Job("third", 5, 30),
        Job("low", 1, 1),
    ]
    assert [j.name for j in schedule_tasks(jobs)] == ["first", "second", "third", "low"]
