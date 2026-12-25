import time
import uuid

import pytest

from visioniq.core.ids import uuid7, uuid7_timestamp_ms


def test_uuid7_has_version_7_and_rfc_variant() -> None:
    value = uuid7()

    assert value.version == 7
    assert value.variant == uuid.RFC_4122


def test_uuid7_embeds_the_current_millisecond_timestamp() -> None:
    before = time.time_ns() // 1_000_000
    value = uuid7()
    after = time.time_ns() // 1_000_000

    assert before <= uuid7_timestamp_ms(value) <= after


def test_uuid7_sorts_by_creation_time_across_milliseconds() -> None:
    values = [
        uuid7(timestamp_ms=ms) for ms in (1_700_000_000_000, 1_700_000_000_001, 1_800_000_000_000)
    ]

    assert values == sorted(values)
    assert [uuid7_timestamp_ms(v) for v in values] == [
        1_700_000_000_000,
        1_700_000_000_001,
        1_800_000_000_000,
    ]


def test_uuid7_values_are_unique_within_the_same_millisecond() -> None:
    values = {uuid7(timestamp_ms=1_700_000_000_000) for _ in range(10_000)}

    assert len(values) == 10_000


@pytest.mark.parametrize("timestamp_ms", [-1, 1 << 48])
def test_uuid7_rejects_out_of_range_timestamps(timestamp_ms: int) -> None:
    with pytest.raises(ValueError, match="48 bits"):
        uuid7(timestamp_ms=timestamp_ms)


def test_timestamp_extraction_rejects_other_uuid_versions() -> None:
    with pytest.raises(ValueError, match="version 7"):
        uuid7_timestamp_ms(uuid.uuid4())
