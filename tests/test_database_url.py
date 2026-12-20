import pytest

from scripts.check_database_url import inspect_database_url


def test_valid_url_reports_only_non_sensitive_properties():
    dsn = "postgresql://sacco_user:super-secret%40pass@db.example.test:5432/sacco"
    details = inspect_database_url(dsn)

    assert details == {
        "scheme": "postgresql",
        "host_present": True,
        "port_present": True,
        "username_present": True,
        "password_present": True,
        "database_present": True,
    }
    assert "super-secret" not in repr(details)
    assert "sacco_user" not in repr(details)
    assert "db.example.test" not in repr(details)


@pytest.mark.parametrize(
    "dsn",
    [
        "",
        "postgresql://user:secret/db",
        "mysql://user:secret@db.example.test/database",
        "postgresql://user@db.example.test/database",
        "postgresql://user:secret@db.example.test/",
        "postgresql://user:secret@db.example.test:99999/database",
        "postgresql://user:secret@[not-an-ipv6-host/database",
    ],
)
def test_invalid_urls_fail_without_echoing_input(dsn):
    with pytest.raises(ValueError) as error:
        inspect_database_url(dsn)

    assert "secret" not in str(error.value)
    if dsn:
        assert dsn not in str(error.value)


def test_encoded_reserved_characters_in_password_are_accepted():
    details = inspect_database_url(
        "postgresql://user:p%40ss%3Aword@db.example.test/database"
    )

    assert details["password_present"] is True
    assert "p%40ss" not in repr(details)
