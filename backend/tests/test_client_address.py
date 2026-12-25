from ipaddress import IPv4Address, IPv6Address

import pytest

from tests.conftest import TEST_TRUSTED_PROXY
from visioniq.core.config import Environment
from visioniq.core.security.client_address import (
    FORWARDED_HEADER_MAX_ENTRIES,
    ClientAddress,
    ClientIpUnavailable,
    IpPolicy,
    ReasonLogThrottle,
    TrustedProxies,
    ip_policy,
    resolve_client_address,
)

TRUSTED = TrustedProxies([TEST_TRUSTED_PROXY])
CLIENT = "203.0.113.9"


def _scope(
    peer: str | None = TEST_TRUSTED_PROXY, forwarded: list[str] | None = None
) -> dict[str, object]:
    headers = [(b"x-forwarded-for", value.encode()) for value in forwarded or []]
    return {
        "type": "http",
        "client": (peer, 51234) if peer is not None else None,
        "headers": headers,
    }


def _resolve(peer: str | None = TEST_TRUSTED_PROXY, *forwarded: str) -> ClientAddress:
    return resolve_client_address(_scope(peer, list(forwarded)), TRUSTED)


def test_without_trusted_proxies_no_address_is_reliable_and_the_header_is_ignored() -> None:
    address = resolve_client_address(_scope(CLIENT, [CLIENT]), TrustedProxies([]))

    assert address == ClientAddress(None, ClientIpUnavailable.NO_TRUSTED_PROXY)


@pytest.mark.parametrize("peer", [None, "testclient", "", "unix:/run/api.sock"])
def test_missing_or_non_ip_connection_address(peer: str | None) -> None:
    assert _resolve(peer, CLIENT).unavailable_reason is ClientIpUnavailable.PEER_UNAVAILABLE


def test_spoofed_header_from_an_untrusted_connection_is_ignored() -> None:
    address = _resolve("198.51.100.77", CLIENT)

    assert address == ClientAddress(None, ClientIpUnavailable.BYPASSED_PROXY)


def test_rewritten_address_from_plain_uvicorn_counts_as_bypassed() -> None:
    # If someone runs bare `uvicorn`, its proxy handling may replace the connection address with
    # a forwarded value. That address is not a configured proxy, so it is never trusted.
    assert _resolve(CLIENT).unavailable_reason is ClientIpUnavailable.BYPASSED_PROXY


def test_single_forwarded_address_from_the_trusted_proxy() -> None:
    assert _resolve(TEST_TRUSTED_PROXY, CLIENT) == ClientAddress(IPv4Address(CLIENT))


def test_spoofed_entries_on_the_left_are_ignored() -> None:
    assert _resolve(TEST_TRUSTED_PROXY, f"198.51.100.1, garbage, {CLIENT}").ip == IPv4Address(
        CLIENT
    )


def test_trusted_hops_are_skipped_from_the_right() -> None:
    assert _resolve(TEST_TRUSTED_PROXY, f"{CLIENT}, {TEST_TRUSTED_PROXY}").ip == IPv4Address(CLIENT)


def test_multiple_header_lines_are_combined_in_order() -> None:
    assert _resolve(TEST_TRUSTED_PROXY, "198.51.100.1", CLIENT).ip == IPv4Address(CLIENT)


@pytest.mark.parametrize("forwarded", [[], [""], ["   "]])
def test_missing_forwarded_header(forwarded: list[str]) -> None:
    address = _resolve(TEST_TRUSTED_PROXY, *forwarded)

    assert address.unavailable_reason is ClientIpUnavailable.FORWARDED_MISSING


@pytest.mark.parametrize(
    "value",
    [
        "unknown",
        f"{CLIENT}:443",
        "[2001:db8::1]",
        f"{CLIENT}, garbage",
        f"{CLIENT},,",
        "0.0.0.0",  # noqa: S104 - unspecified address under test
        "::",
        "224.0.0.1",
        "ff02::1",
        "fe80::1%eth0",
        "1" * 1100,
        ",".join([CLIENT] * (FORWARDED_HEADER_MAX_ENTRIES + 1)),
    ],
    ids=[
        "unknown",
        "port",
        "brackets",
        "rightmost-garbage",
        "empty-entries",
        "unspecified-v4",
        "unspecified-v6",
        "multicast-v4",
        "multicast-v6",
        "zone-id",
        "oversized",
        "too-many-entries",
    ],
)
def test_invalid_forwarded_values(value: str) -> None:
    address = _resolve(TEST_TRUSTED_PROXY, value)

    assert address == ClientAddress(None, ClientIpUnavailable.FORWARDED_INVALID)


def test_only_trusted_entries_exhaust_the_chain() -> None:
    address = _resolve(TEST_TRUSTED_PROXY, TEST_TRUSTED_PROXY)

    assert address.unavailable_reason is ClientIpUnavailable.FORWARDED_EXHAUSTED


def test_ipv4_mapped_addresses_become_ipv4() -> None:
    assert _resolve(f"::ffff:{TEST_TRUSTED_PROXY}", f"::ffff:{CLIENT}").ip == IPv4Address(CLIENT)


def test_ipv6_clients_are_grouped_by_64_for_rate_limits() -> None:
    address = _resolve(TEST_TRUSTED_PROXY, "2001:db8:1:2:3:4:5:6")

    assert address.ip == IPv6Address("2001:db8:1:2:3:4:5:6")
    assert address.rate_limit_identity == "2001:db8:1:2::/64"
    assert ClientAddress(IPv4Address(CLIENT)).rate_limit_identity == CLIENT
    assert ClientAddress(None, ClientIpUnavailable.BYPASSED_PROXY).rate_limit_identity is None


@pytest.mark.parametrize("environment", list(Environment))
@pytest.mark.parametrize("reason", list(ClientIpUnavailable))
def test_ip_policy_by_environment(environment: Environment, reason: ClientIpUnavailable) -> None:
    unavailable = ClientAddress(None, reason)
    expected = IpPolicy.REJECT if environment is Environment.PRODUCTION else IpPolicy.WITHOUT_IP

    assert ip_policy(environment, unavailable) is expected
    assert ip_policy(environment, ClientAddress(IPv4Address(CLIENT))) is IpPolicy.WITH_IP


def test_reason_log_throttle_logs_once_per_interval_and_counts_the_rest() -> None:
    now = [0.0]
    throttle = ReasonLogThrottle(interval_s=60, clock=lambda: now[0])

    assert throttle.check("bypassed_proxy") == 0
    assert throttle.check("bypassed_proxy") is None
    assert throttle.check("bypassed_proxy") is None
    assert throttle.check("forwarded_missing") == 0  # independent per reason
    now[0] = 61
    assert throttle.check("bypassed_proxy") == 2
    assert throttle.check("bypassed_proxy") is None
