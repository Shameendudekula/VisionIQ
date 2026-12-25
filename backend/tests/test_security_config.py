from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from tests.conftest import TEST_SECRET_KEY, make_production_settings, make_settings
from visioniq.core.config import Environment, RateLimitSpec, Settings

# Settings built from the environment need the required database URL (Step 0).
pytestmark = pytest.mark.usefixtures("database_url_env")


def test_valid_production_settings_are_accepted(tmp_path: Path) -> None:
    settings = make_production_settings(tmp_path)

    assert settings.cookie_secure is True
    assert settings.trusted_proxies == ["10.0.0.10/32"]


def test_production_requires_a_secret_key(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_SECRET_KEY is required"):
        make_production_settings(tmp_path, secret_key=None)


@pytest.mark.parametrize(
    "value",
    ["too-short", "a" * 64, "ab" * 20, "0123456789" * 3],
    ids=["short", "one-char", "two-chars", "too-short-but-varied"],
)
def test_weak_secret_keys_are_rejected_in_every_environment(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_SECRET_KEY"):
        make_settings(tmp_path, secret_key=SecretStr(value))


def test_blank_secret_key_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISIONIQ_SECRET_KEY", "   ")

    assert Settings(_env_file=None).secret_key is None


def test_secret_key_never_appears_in_repr_or_dumps(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    assert TEST_SECRET_KEY not in repr(settings)
    assert TEST_SECRET_KEY not in str(settings.model_dump())
    assert TEST_SECRET_KEY not in settings.model_dump_json()


def test_production_requires_trusted_proxies(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_TRUSTED_PROXIES is required"):
        make_production_settings(tmp_path, trusted_proxies=[])


@pytest.mark.parametrize(
    "entry", ["*", "0.0.0.0/0", "::/0", "10.0.0.1/24", "not-an-address", "10.0.0.300"]
)
def test_unsafe_or_malformed_trusted_proxies_are_rejected(tmp_path: Path, entry: str) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, trusted_proxies=[entry])


def test_trusted_proxies_accept_a_comma_separated_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VISIONIQ_TRUSTED_PROXIES", "10.0.0.10, 172.30.0.0/24 ,fd00::1")

    assert Settings(_env_file=None).trusted_proxies == [
        "10.0.0.10/32",
        "172.30.0.0/24",
        "fd00::1/128",
    ]


@pytest.mark.parametrize("origins", [["http://app.example.test"], []])
def test_production_requires_https_origins(tmp_path: Path, origins: list[str]) -> None:
    with pytest.raises(ValidationError, match="https://"):
        make_production_settings(tmp_path, cors_origins=origins)


def test_production_refuses_insecure_cookies(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_SESSION_COOKIE_SECURE"):
        make_production_settings(tmp_path, session_cookie_secure=False)


def test_secure_cookies_default_to_production_only(tmp_path: Path) -> None:
    assert make_settings(tmp_path).cookie_secure is False
    assert make_production_settings(tmp_path).cookie_secure is True
    assert make_settings(tmp_path, session_cookie_secure=True).cookie_secure is True


@pytest.mark.parametrize(
    ("lifetime", "idle"),
    [
        (timedelta(minutes=30), timedelta(minutes=10)),  # lifetime below 1 hour
        (timedelta(days=31), timedelta(hours=1)),  # lifetime above 30 days
        (timedelta(days=7), timedelta(days=8)),  # idle longer than lifetime
        (timedelta(days=7), timedelta(minutes=1)),  # idle below 5 minutes
    ],
)
def test_invalid_session_timeouts_are_rejected(
    tmp_path: Path, lifetime: timedelta, idle: timedelta
) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_SESSION"):
        make_settings(tmp_path, session_lifetime=lifetime, session_idle_timeout=idle)


def test_rate_limits_parse_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISIONIQ_RATE_LIMIT_REGISTER_IP", " 40/7200 ")

    spec = Settings(_env_file=None).rate_limit_register_ip

    assert spec == RateLimitSpec(limit=40, window_s=7200)
    assert spec.window_ms == 7_200_000
    assert str(spec) == "40/7200"


@pytest.mark.parametrize("value", ["0/60", "5", "5/0", "x/60", "5/100000", "-1/60", "5/60/1"])
def test_invalid_rate_limits_are_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("VISIONIQ_RATE_LIMIT_LOGIN_IP", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_account_rules_must_share_one_window(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="same window"):
        make_settings(tmp_path, rate_limit_login_email_device=RateLimitSpec(5, 1800))


def test_default_per_account_ceiling_is_20_guesses_per_hour(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    normal, device = settings.rate_limit_login_email, settings.rate_limit_login_email_device
    assert normal.limit + device.limit == 20
    assert normal.window_s == device.window_s == 3600


def test_registration_limits_have_no_global_rule(tmp_path: Path) -> None:
    names = set(type(make_settings(tmp_path)).model_fields)

    assert {"rate_limit_register_email", "rate_limit_register_ip"} <= names
    assert not any("global" in name for name in names)


def test_hashing_concurrency_must_leave_logins_a_slot(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, password_hash_concurrency=1)


def test_settings_cannot_change_argon2_parameters(tmp_path: Path) -> None:
    names = set(type(make_settings(tmp_path)).model_fields)

    assert not any(part in name for name in names for part in ("argon", "time_cost", "memory"))


# ── Trusted proxies: exact addresses in production ─────────────


@pytest.mark.parametrize("entry", ["172.30.0.10", "172.30.0.10/32"])
def test_production_accepts_an_exact_ipv4_proxy(tmp_path: Path, entry: str) -> None:
    settings = make_production_settings(tmp_path, trusted_proxies=[entry])

    assert settings.trusted_proxies == ["172.30.0.10/32"]


@pytest.mark.parametrize("entry", ["fd00::10", "fd00::10/128"])
def test_production_accepts_an_exact_ipv6_proxy(tmp_path: Path, entry: str) -> None:
    settings = make_production_settings(tmp_path, trusted_proxies=[entry])

    assert settings.trusted_proxies == ["fd00::10/128"]


@pytest.mark.parametrize(
    "proxies",
    [["10.0.0.0/8"], ["172.30.0.0/24"], ["fd00::/64"], ["10.0.0.10", "172.30.0.0/31"]],
    ids=["ipv4-/8", "ipv4-/24", "ipv6-/64", "mixed-with-a-network"],
)
def test_production_rejects_proxy_networks(tmp_path: Path, proxies: list[str]) -> None:
    with pytest.raises(ValidationError, match="exact proxy addresses"):
        make_production_settings(tmp_path, trusted_proxies=proxies)


@pytest.mark.parametrize("environment", [Environment.DEVELOPMENT, Environment.TEST])
def test_development_and_test_may_list_proxy_networks(
    tmp_path: Path, environment: Environment
) -> None:
    settings = make_settings(
        tmp_path,
        environment=environment,
        trusted_proxies=["10.0.0.0/8", "172.30.0.0/24", "fd00::/64", "10.255.0.1"],
    )

    assert settings.trusted_proxies == ["10.0.0.0/8", "172.30.0.0/24", "fd00::/64", "10.255.0.1/32"]


@pytest.mark.parametrize(
    "proxies",
    [["10.0.0.10", "10.0.0.10"], ["10.0.0.10", "10.0.0.10/32"], ["fd00::1", "fd00:0:0::1/128"]],
    ids=["same-text", "address-and-/32", "ipv6-spellings"],
)
def test_duplicate_trusted_proxies_are_rejected(tmp_path: Path, proxies: list[str]) -> None:
    with pytest.raises(ValidationError, match="more than once"):
        make_settings(tmp_path, trusted_proxies=proxies)


# ── Combined per-account login ceiling ─────────────────────────


@pytest.mark.parametrize(
    ("normal", "device"),
    [(15, 5), (10, 5), (15, 3), (1, 1), (10, 10)],
    ids=["default-15+5", "stricter-10+5", "stricter-15+3", "minimal-1+1", "boundary-10+10"],
)
def test_account_ceiling_of_20_is_accepted(tmp_path: Path, normal: int, device: int) -> None:
    settings = make_settings(
        tmp_path,
        rate_limit_login_email=RateLimitSpec(normal, 3600),
        rate_limit_login_email_device=RateLimitSpec(device, 3600),
    )

    assert (
        settings.rate_limit_login_email.limit + settings.rate_limit_login_email_device.limit <= 20
    )


@pytest.mark.parametrize(("normal", "device"), [(16, 5), (15, 6), (20, 1), (100, 100)])
def test_account_ceiling_above_20_is_rejected(tmp_path: Path, normal: int, device: int) -> None:
    with pytest.raises(ValidationError, match="at most 20"):
        make_settings(
            tmp_path,
            rate_limit_login_email=RateLimitSpec(normal, 3600),
            rate_limit_login_email_device=RateLimitSpec(device, 3600),
        )


def test_account_ceiling_is_enforced_in_production_too(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="at most 20"):
        make_production_settings(tmp_path, rate_limit_login_email=RateLimitSpec(16, 3600))


def test_account_ceiling_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISIONIQ_RATE_LIMIT_LOGIN_EMAIL", "18/3600")

    with pytest.raises(ValidationError, match="configured: 23"):
        Settings(_env_file=None)


def test_different_account_windows_remain_rejected_within_the_ceiling(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="same window"):
        make_settings(
            tmp_path,
            rate_limit_login_email=RateLimitSpec(10, 3600),
            rate_limit_login_email_device=RateLimitSpec(5, 7200),
        )


# ── Shared account window: at least one hour ───────────────────


def _settings_for(environment: Environment, tmp_path: Path, **overrides: object) -> Settings:
    if environment is Environment.PRODUCTION:
        return make_production_settings(tmp_path, **overrides)
    return make_settings(tmp_path, environment=environment, **overrides)


@pytest.mark.parametrize("environment", list(Environment))
@pytest.mark.parametrize(
    ("normal", "device"),
    [
        (RateLimitSpec(15, 3600), RateLimitSpec(5, 3600)),
        (RateLimitSpec(15, 7200), RateLimitSpec(5, 7200)),
    ],
    ids=["default-15+5-3600s", "15+5-7200s"],
)
def test_account_window_of_at_least_one_hour_is_accepted(
    tmp_path: Path, environment: Environment, normal: RateLimitSpec, device: RateLimitSpec
) -> None:
    settings = _settings_for(
        environment,
        tmp_path,
        rate_limit_login_email=normal,
        rate_limit_login_email_device=device,
    )

    assert settings.rate_limit_login_email.window_s == normal.window_s >= 3600


def test_default_account_window_is_one_hour_in_every_environment(tmp_path: Path) -> None:
    for environment in Environment:
        settings = _settings_for(environment, tmp_path)
        assert settings.rate_limit_login_email.window_s == 3600
        assert settings.rate_limit_login_email_device.window_s == 3600


@pytest.mark.parametrize("environment", list(Environment))
@pytest.mark.parametrize("window_s", [3599, 1800, 1], ids=["3599s", "1800s", "1s"])
def test_account_window_below_one_hour_is_rejected(
    tmp_path: Path, environment: Environment, window_s: int
) -> None:
    with pytest.raises(ValidationError, match="at least 3600 seconds"):
        _settings_for(
            environment,
            tmp_path,
            rate_limit_login_email=RateLimitSpec(15, window_s),
            rate_limit_login_email_device=RateLimitSpec(5, window_s),
        )


@pytest.mark.parametrize("environment", list(Environment))
@pytest.mark.parametrize(
    ("normal_window", "device_window"), [(3600, 7200), (7200, 3600), (3600, 1)]
)
def test_different_account_windows_are_rejected_in_every_environment(
    tmp_path: Path, environment: Environment, normal_window: int, device_window: int
) -> None:
    with pytest.raises(ValidationError, match="same window"):
        _settings_for(
            environment,
            tmp_path,
            rate_limit_login_email=RateLimitSpec(15, normal_window),
            rate_limit_login_email_device=RateLimitSpec(5, device_window),
        )


def test_short_account_window_from_the_environment_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VISIONIQ_RATE_LIMIT_LOGIN_EMAIL", "15/1800")
    monkeypatch.setenv("VISIONIQ_RATE_LIMIT_LOGIN_EMAIL_DEVICE", "5/1800")

    with pytest.raises(ValidationError, match="configured: 1800"):
        Settings(_env_file=None)
