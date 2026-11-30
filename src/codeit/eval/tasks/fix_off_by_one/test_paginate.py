import pytest
from paginate import paginate


def test_first_page() -> None:
    assert paginate([1, 2, 3, 4, 5], page=1, page_size=2) == [1, 2]


def test_second_page() -> None:
    assert paginate([1, 2, 3, 4, 5], page=2, page_size=2) == [3, 4]


def test_last_partial_page() -> None:
    assert paginate([1, 2, 3, 4, 5], page=3, page_size=2) == [5]


def test_invalid_args() -> None:
    with pytest.raises(ValueError):
        paginate([1, 2], page=0, page_size=2)
