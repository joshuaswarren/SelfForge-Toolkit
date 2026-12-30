from task_module import add, reference_add


def test_add_matches_reference():
    for a, b in [(0, 0), (1, 2), (-3, 5), (10**6, 7), (2.5, 0.5)]:
        assert add(a, b) == reference_add(a, b)
