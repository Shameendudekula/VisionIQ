"""Establish the client IP address for rate limiting (docs/security.md#client-addresses).

Uvicorn's own proxy-header handling is always disabled (see :mod:`visioniq.server`): it would
overwrite the connection address, and then nobody could tell whether a request really came
through the trusted proxy. Instead this module sees the raw connection address and decides.

An address is *reliable* only if the connection comes from a configured trusted proxy and the
proxy chain in ``X-Forwarded-For`` resolves, right to left, to a plain IP address that is not
itself a trusted proxy. Entries further left are client-controlled and never consulted. Every
other case yields "unavailable" with a reason code — never a shared "unknown" bucket.

What happens without a reliable address depends on the environment (:func:`ip_policy`):
production rejects login and registration before any Redis, database or hashing work;
development and test skip IP-based limits (account-based limits still apply).
"""

import hmac
import ipaddress
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network
from typing import Final

from starlette.datastructures import Headers
from starlette.types import Scope

from visioniq.core.config import Environment

FORWARDED_HEADER_MAX_LENGTH: Final = 1024
FORWARDED_HEADER_MAX_ENTRIES: Final = 20
IPV6_RATE_LIMIT_PREFIX: Final = 64

IPAddress = IPv4Address | IPv6Address


class ClientIpUnavailable(StrEnum):
    NO_TRUSTED_PROXY = "no_trusted_proxy"
    PEER_UNAVAILABLE = "peer_unavailable"
    BYPASSED_PROXY = "bypassed_proxy"
    FORWARDED_MISSING = "forwarded_missing"
    FORWARDED_INVALID = "forwarded_invalid"
    FORWARDED_EXHAUSTED = "forwarded_exhausted"


@dataclass(frozen=True, slots=True)
class ClientAddress:
    ip: IPAddress | None
    unavailable_reason: ClientIpUnavailable | None = None

    @property
    def rate_limit_identity(self) -> str | None:
        """The string HMAC'd into IP rate-limit keys. IPv6 clients are grouped by /64, because one
        subscriber typically controls a whole /64."""
        if self.ip is None:
            return None
        if isinstance(self.ip, IPv6Address):
            return str(IPv6Network((self.ip, IPV6_RATE_LIMIT_PREFIX), strict=False))
        return str(self.ip)


class TrustedProxies:
    def __init__(self, entries: Iterable[str]) -> None:
        self._networks: tuple[IPv4Network | IPv6Network, ...] = tuple(
            ipaddress.ip_network(entry, strict=True) for entry in entries
        )

    def __bool__(self) -> bool:
        return bool(self._networks)

    def __contains__(self, address: object) -> bool:
        return isinstance(address, IPv4Address | IPv6Address) and any(
            address in network for network in self._networks
        )


def _parse_ip(text: str) -> IPAddress | None:
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(address, IPv6Address):
        if address.scope_id is not None:
            return None
        if address.ipv4_mapped is not None:
            return address.ipv4_mapped
    return address


def _usable_client(address: IPAddress) -> bool:
    return not (address.is_unspecified or address.is_multicast)


EDGE_SECRET_HEADER: Final = "x-visioniq-edge"
EDGE_CLIENT_HEADER: Final = "x-real-ip"
EDGE_EXEMPT_PREFIX: Final = "/api/v1/health"


class EdgeProxy:
    """An attested edge proxy (Vercel): it proves itself with a shared secret header and reports
    the visitor's address in ``X-Real-IP``, which it overwrites on every request. Its own address
    is not fixed, so it cannot be a :class:`TrustedProxies` entry."""

    def __init__(self, secret: str | None) -> None:
        self._secret = secret.encode() if secret else None

    def __bool__(self) -> bool:
        return self._secret is not None

    def attested(self, headers: Headers) -> bool:
        values = headers.getlist(EDGE_SECRET_HEADER)
        return (
            self._secret is not None
            and len(values) == 1
            and hmac.compare_digest(values[0].encode(), self._secret)
        )


def _edge_address(scope: Scope, edge: EdgeProxy) -> ClientAddress:
    headers = Headers(scope=scope)
    if not edge.attested(headers):
        return ClientAddress(None, ClientIpUnavailable.BYPASSED_PROXY)
    values = headers.getlist(EDGE_CLIENT_HEADER)
    if not values:
        return ClientAddress(None, ClientIpUnavailable.FORWARDED_MISSING)
    address = _parse_ip(values[0].strip()) if len(values) == 1 else None
    if address is None or not _usable_client(address):
        return ClientAddress(None, ClientIpUnavailable.FORWARDED_INVALID)
    return ClientAddress(address)


def resolve_client_address(
    scope: Scope, trusted: TrustedProxies, edge: EdgeProxy | None = None
) -> ClientAddress:
    if edge:
        return _edge_address(scope, edge)
    if not trusted:
        return ClientAddress(None, ClientIpUnavailable.NO_TRUSTED_PROXY)
    client = scope.get("client")
    peer = _parse_ip(client[0]) if client else None
    if peer is None:
        return ClientAddress(None, ClientIpUnavailable.PEER_UNAVAILABLE)
    if peer not in trusted:
        # Not from the proxy: X-Forwarded-For is ignored entirely, and the peer is not a client
        # we can identify (production never exposes the API port directly).
        return ClientAddress(None, ClientIpUnavailable.BYPASSED_PROXY)

    raw = ",".join(Headers(scope=scope).getlist("x-forwarded-for"))
    if not raw.strip():
        return ClientAddress(None, ClientIpUnavailable.FORWARDED_MISSING)
    if len(raw) > FORWARDED_HEADER_MAX_LENGTH:
        return ClientAddress(None, ClientIpUnavailable.FORWARDED_INVALID)
    entries = [entry.strip() for entry in raw.split(",")]
    if len(entries) > FORWARDED_HEADER_MAX_ENTRIES:
        return ClientAddress(None, ClientIpUnavailable.FORWARDED_INVALID)
    for entry in reversed(entries):
        address = _parse_ip(entry)
        if address is None:
            # Never fall back to entries further left: those are client-controlled.
            return ClientAddress(None, ClientIpUnavailable.FORWARDED_INVALID)
        if address in trusted:
            continue
        if not _usable_client(address):
            return ClientAddress(None, ClientIpUnavailable.FORWARDED_INVALID)
        return ClientAddress(address)
    return ClientAddress(None, ClientIpUnavailable.FORWARDED_EXHAUSTED)


class IpPolicy(StrEnum):
    WITH_IP = "with_ip"  # apply IP-based and account-based limits
    WITHOUT_IP = "without_ip"  # development/test: account-based limits only
    REJECT = "reject"  # production: refuse before any Redis, database or hashing work


def ip_policy(environment: Environment, address: ClientAddress) -> IpPolicy:
    if address.ip is not None:
        return IpPolicy.WITH_IP
    if environment is Environment.PRODUCTION:
        return IpPolicy.REJECT
    return IpPolicy.WITHOUT_IP


class ReasonLogThrottle:
    """At most one log line per reason per interval per process; counts what it suppressed."""

    def __init__(
        self, interval_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._interval_s = interval_s
        self._clock = clock
        self._last_logged: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}

    def check(self, reason: str) -> int | None:
        """None: stay quiet. Otherwise log now; the value is how many were suppressed since."""
        now = self._clock()
        last = self._last_logged.get(reason)
        if last is not None and now - last < self._interval_s:
            self._suppressed[reason] = self._suppressed.get(reason, 0) + 1
            return None
        self._last_logged[reason] = now
        return self._suppressed.pop(reason, 0)
