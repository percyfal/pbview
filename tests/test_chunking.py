import pytest

from pbview import config
from pbview.model.chunking import position_chunk_size


@pytest.mark.parametrize(
    ("n_columns", "expected"),
    [
        (1, 25_000_000),
        (32, 781_250),  # 128 B per position: 100 MB / 128 B
        (250, 100_000),  # exactly at the floor
        (2000, 100_000),  # the floor wins: 12,500 positions would be tiny
    ],
)
def test_position_chunk_size_targets_the_bytes_per_chunk(n_columns, expected):
    assert position_chunk_size(n_columns, 4, 100_000_000, 100_000) == expected


def test_a_chunk_is_about_the_target_above_the_floor():
    n = 32
    size = position_chunk_size(n, 4, 100_000_000, 100_000)
    assert size * n * 4 <= 100_000_000 < (size + 1) * n * 4


def test_position_chunk_size_floor_can_be_lowered():
    assert position_chunk_size(2000, 4, 100_000_000, min_positions=1) == 12_500


def test_position_chunk_size_defaults_come_from_the_config():
    assert position_chunk_size(32, config.DEFAULT_ITEMSIZE) == max(
        config.MIN_POSITION_CHUNK_SIZE, config.TARGET_BYTES // (32 * 4)
    )
    assert isinstance(config.MIN_POSITION_CHUNK_SIZE, int)  # also from the env


@pytest.mark.parametrize("n_columns, itemsize", [(0, 4), (4, 0), (-1, 4)])
def test_position_chunk_size_needs_columns_and_bytes(n_columns, itemsize):
    with pytest.raises(ValueError, match="at least one column"):
        position_chunk_size(n_columns, itemsize)
