import sqlite3
import threading
from pathlib import Path

import pytest

from ffa.store import Migration, MigrationError, current_version, load_migrations, migrate

V1 = Migration(1, "create_things", "CREATE TABLE things (id INTEGER PRIMARY KEY, league_id TEXT);")
V2 = Migration(2, "add_label", "ALTER TABLE things ADD COLUMN label TEXT;")
V3 = Migration(3, "create_notes", "CREATE TABLE notes (id INTEGER PRIMARY KEY);")


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    return sqlite3.connect(str(path), isolation_level=None, timeout=5.0)


def tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {r[0] for r in rows}


def columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


# -- applying ------------------------------------------------------------------------


def test_fresh_database_gets_every_migration_in_order() -> None:
    conn = connect()
    assert migrate(conn, [V1, V2, V3]) == [1, 2, 3]
    assert {"things", "notes", "schema_migrations"} <= tables(conn)
    assert columns(conn, "things") == ["id", "league_id", "label"]
    assert current_version(conn) == 3


def test_rerunning_is_a_no_op() -> None:
    conn = connect()
    migrate(conn, [V1, V2])
    assert migrate(conn, [V1, V2]) == []
    assert current_version(conn) == 2


def test_upgrade_applies_only_the_new_migrations_and_keeps_data() -> None:
    conn = connect()
    migrate(conn, [V1])
    conn.execute("INSERT INTO things (league_id) VALUES ('L1')")
    assert migrate(conn, [V1, V2, V3]) == [2, 3]
    assert conn.execute("SELECT league_id, label FROM things").fetchall() == [("L1", None)]


def test_history_records_name_checksum_and_time() -> None:
    conn = connect()
    migrate(conn, [V1])
    version, name, checksum, applied_at = conn.execute(
        "SELECT version, name, checksum, applied_at FROM schema_migrations"
    ).fetchone()
    assert (version, name, checksum) == (1, "create_things", V1.checksum)
    assert applied_at.endswith("+00:00")


def test_current_version_of_a_database_never_migrated_is_zero() -> None:
    assert current_version(connect()) == 0


# -- atomicity ---------------------------------------------------------------------------


def test_a_failing_migration_rolls_back_everything_including_earlier_ones() -> None:
    broken = Migration(3, "broken", "CREATE TABLE half_done (id INTEGER);\nSELECT * FROM missing;")
    conn = connect()
    with pytest.raises(MigrationError, match=r"0003_broken failed"):
        migrate(conn, [V1, V2, broken])
    assert "things" not in tables(conn)  # V1 and V2 were undone as well
    assert "half_done" not in tables(conn)
    assert current_version(conn) == 0
    assert not conn.in_transaction


def test_a_failed_upgrade_leaves_the_existing_schema_intact() -> None:
    conn = connect()
    migrate(conn, [V1])
    with pytest.raises(MigrationError):
        migrate(conn, [V1, Migration(2, "broken", "ALTER TABLE nope ADD COLUMN x TEXT;")])
    assert current_version(conn) == 1
    assert columns(conn, "things") == ["id", "league_id"]
    assert migrate(conn, [V1, V2]) == [2]  # and a fixed migration can still apply


# -- protection --------------------------------------------------------------------------


def test_editing_an_applied_migration_is_refused() -> None:
    conn = connect()
    migrate(conn, [V1])
    edited = Migration(1, "create_things", "CREATE TABLE things (id INTEGER PRIMARY KEY);")
    with pytest.raises(MigrationError, match="edited after it was applied"):
        migrate(conn, [edited])


def test_line_ending_differences_do_not_count_as_an_edit() -> None:
    conn = connect()
    migrate(conn, [Migration(1, "t", "CREATE TABLE t (\n id INTEGER\n);\n")])
    assert migrate(conn, [Migration(1, "t", "CREATE TABLE t (\r\n id INTEGER\r\n);\r\n")]) == []


def test_a_database_from_newer_code_is_refused() -> None:
    conn = connect()
    migrate(conn, [V1, V2, V3])
    with pytest.raises(MigrationError, match=r"newer code"):
        migrate(conn, [V1, V2])
    assert current_version(conn) == 3  # untouched


def test_versions_must_be_contiguous_from_one() -> None:
    with pytest.raises(MigrationError, match="no gaps or repeats"):
        migrate(connect(), [V1, V3])
    with pytest.raises(MigrationError, match="no gaps or repeats"):
        migrate(connect(), [V2])
    with pytest.raises(MigrationError, match="no gaps or repeats"):
        migrate(connect(), [V1, Migration(1, "again", "SELECT 1;")])


def test_needs_an_autocommit_connection() -> None:
    with pytest.raises(MigrationError, match="autocommit"):
        migrate(sqlite3.connect(":memory:"), [V1])  # default mode opens implicit transactions


def test_incomplete_final_statement_is_rejected_not_silently_dropped() -> None:
    conn = connect()
    with pytest.raises(MigrationError, match="incomplete statement"):
        migrate(
            conn,
            [Migration(1, "oops", "CREATE TABLE a (id INTEGER);\nCREATE TABLE b (id INTEGER)")],
        )
    assert "a" not in tables(conn)


def test_comments_and_triggers_are_handled() -> None:
    sql = """
    -- a leading comment; with a semicolon in it
    CREATE TABLE audit (n INTEGER);
    CREATE TABLE src (id INTEGER);
    CREATE TRIGGER src_ai AFTER INSERT ON src
    BEGIN
        INSERT INTO audit (n) VALUES (NEW.id);
        INSERT INTO audit (n) VALUES (NEW.id * 10);
    END;
    -- trailing comment
    """
    conn = connect()
    migrate(conn, [Migration(1, "trigger", sql)])
    conn.execute("INSERT INTO src (id) VALUES (7)")
    assert conn.execute("SELECT n FROM audit ORDER BY n").fetchall() == [(7,), (70,)]


# -- concurrency ------------------------------------------------------------------------


def test_two_processes_migrating_at_once_apply_each_migration_once(tmp_path: Path) -> None:
    db = tmp_path / "race.sqlite"
    barrier = threading.Barrier(4)
    results: list[list[int]] = []
    errors: list[BaseException] = []

    def worker() -> None:
        conn = connect(db)
        try:
            barrier.wait(timeout=5)
            results.append(migrate(conn, [V1, V2, V3]))
        except BaseException as exc:
            errors.append(exc)
        finally:
            conn.close()

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)

    assert errors == []
    assert sorted(results, key=len) == [[], [], [], [1, 2, 3]]  # exactly one did the work
    assert current_version(connect(db)) == 3


def test_a_migrator_blocked_by_another_writer_stops_before_reading_or_changing_anything(
    tmp_path: Path,
) -> None:
    """The write lock is taken up front, so "what is pending?" cannot go stale.

    Weakening it to a deferred transaction would let this migrator read history, then
    fail midway through applying; here it must fail at the lock, with nothing touched.
    """
    db = tmp_path / "locked.sqlite"
    setup = connect(db)
    migrate(setup, [V1])  # schema_migrations now exists, so nothing writes before the lock

    other_writer = connect(db)
    other_writer.execute("BEGIN IMMEDIATE")
    blocked = sqlite3.connect(str(db), isolation_level=None, timeout=0.05)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        migrate(blocked, [V1, V2])

    other_writer.execute("ROLLBACK")
    assert current_version(setup) == 1  # V2 never started
    assert migrate(blocked, [V1, V2]) == [2]  # and it succeeds once the lock is free


# -- the migrations shipped with ffa ---------------------------------------------------


def test_packaged_migrations_load_in_order() -> None:
    migrations = load_migrations()
    assert [m.version for m in migrations] == list(range(1, len(migrations) + 1))
    assert migrations[0].name == "initial"


def test_packaged_migrations_apply_cleanly_to_a_fresh_database() -> None:
    conn = connect()
    applied = migrate(conn)
    assert applied == [m.version for m in load_migrations()]
    assert {"leagues", "roster_snapshots", "alerts_sent", "recommendations", "runs"} <= tables(conn)
