import pytest

from tests.conftest import assert_is_test_database


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://localhost:5432/visioniq_dev",
        "postgresql+psycopg://localhost:5432/visioniq",
        "postgresql+psycopg://localhost:5432/test_visioniq",
        "postgresql+psycopg://localhost:5432/",
    ],
)
def test_database_tests_refuse_non_test_databases(url: str) -> None:
    with pytest.raises(RuntimeError, match="must end with '_test'"):
        assert_is_test_database(url)


def test_database_tests_accept_the_designated_test_database() -> None:
    assert_is_test_database("postgresql+psycopg://user:pw@db:5432/visioniq_test")
