import time
from pathlib import Path

from ffa.cache import DiskCache


def test_read_missing_key_is_none(tmp_path: Path) -> None:
    assert DiskCache(tmp_path).read("nope") is None


def test_roundtrip_reports_age(tmp_path: Path) -> None:
    now = time.time()
    cache = DiskCache(tmp_path, clock=lambda: now + 90)
    cache.write("k", b"hello")
    body, age = cache.read("k") or (b"", -1.0)
    assert body == b"hello"
    assert 89 <= age <= 91


def test_write_replaces_and_leaves_no_temp_files(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    cache.write("k", b"one")
    cache.write("k", b"two")
    assert (cache.read("k") or (b"", 0.0))[0] == b"two"
    assert [p.name for p in tmp_path.iterdir() if p.suffix != ".bin"] == []


def test_keys_do_not_collide(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    cache.write("league/1/rosters", b"a")
    cache.write("league/2/rosters", b"b")
    assert (cache.read("league/1/rosters") or (b"", 0.0))[0] == b"a"
    assert (cache.read("league/2/rosters") or (b"", 0.0))[0] == b"b"


def test_creates_missing_directories(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "a" / "b")
    cache.write("k", b"x")
    assert cache.read("k") is not None
