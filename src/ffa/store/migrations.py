"""Lightweight, forward-only SQLite migrations.

Migrations are plain SQL files in ``ffa/store/migrations/`` named ``NNNN_name.sql``
(four digits, starting at 0001 with no gaps). Applied versions are recorded in a
``schema_migrations`` table together with a checksum of the SQL that ran.

Rules the runner enforces:

* All pending migrations apply in one transaction: a database is either fully
  upgraded or untouched. A failing statement rolls everything back.
* An applied migration must never be edited (its checksum would no longer match).
  Change the schema by adding a new migration.
* A database that has migrations this code does not know about was written by newer
  code, and is refused rather than guessed at. There are no downgrades.
* Two processes migrating at once are safe: the second waits for the first, then
  finds nothing left to do.

Limits, by design: no Python-coded migrations, and nothing that needs
``PRAGMA foreign_keys`` toggled (SQLite ignores it inside a transaction).
"""

import hashlib
import re
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources

_FILENAME = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")


class MigrationError(Exception):
    """The migration set or the database is in a state the runner will not touch."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        # Normalize line endings so a Windows checkout does not read as "edited".
        return hashlib.sha256(self.sql.replace("\r\n", "\n").encode()).hexdigest()

    @property
    def label(self) -> str:
        return f"{self.version:04d}_{self.name}"


def load_migrations() -> list[Migration]:
    """Read every migration shipped inside the ``ffa.store`` package, in version order."""
    found: list[Migration] = []
    for entry in (resources.files("ffa.store") / "migrations").iterdir():
        if not entry.name.endswith(".sql"):
            continue
        match = _FILENAME.match(entry.name)
        if match is None:
            raise MigrationError(f"bad migration filename {entry.name!r}: expected NNNN_name.sql")
        found.append(Migration(int(match[1]), match[2], entry.read_text(encoding="utf-8")))
    return _validate(sorted(found, key=lambda m: m.version))


def _validate(migrations: Sequence[Migration]) -> list[Migration]:
    for expected, migration in enumerate(migrations, start=1):
        if migration.version != expected:
            raise MigrationError(
                f"migration versions must run 1, 2, 3, ... with no gaps or repeats: "
                f"expected {expected:04d}, found {migration.label}"
            )
    return list(migrations)


def current_version(conn: sqlite3.Connection) -> int:
    """The highest applied migration version, or 0 for a database never migrated."""
    try:
        row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
    except sqlite3.OperationalError:  # no schema_migrations table yet
        return 0
    return int(row[0] or 0)


def migrate(conn: sqlite3.Connection, migrations: Sequence[Migration] | None = None) -> list[int]:
    """Bring the database up to date and return the versions that were applied.

    ``conn`` must be in autocommit mode (``isolation_level=None``) so the runner
    controls transactions itself.
    """
    if conn.isolation_level is not None or conn.in_transaction:
        raise MigrationError("migrate() needs an autocommit connection with no open transaction")
    known = _validate(migrations if migrations is not None else load_migrations())

    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version INTEGER PRIMARY KEY, name TEXT NOT NULL,"
        " checksum TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )
    conn.execute("BEGIN IMMEDIATE")  # take the write lock before deciding what is pending
    try:
        applied = {
            int(version): checksum
            for version, checksum in conn.execute("SELECT version, checksum FROM schema_migrations")
        }
        _check_history(known, applied)
        pending = [m for m in known if m.version not in applied]
        for migration in pending:
            _apply(conn, migration)
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    return [m.version for m in pending]


def _check_history(known: Sequence[Migration], applied: dict[int, str]) -> None:
    by_version = {m.version: m for m in known}
    unknown = sorted(set(applied) - set(by_version))
    if unknown:
        raise MigrationError(
            f"database has migration(s) {unknown} that this version of the code does not "
            f"know about; it was written by newer code. Upgrade ffa instead of downgrading."
        )
    for version, checksum in applied.items():
        if by_version[version].checksum != checksum:
            raise MigrationError(
                f"migration {by_version[version].label} was edited after it was applied. "
                f"Never change an applied migration; add a new one."
            )


def _apply(conn: sqlite3.Connection, migration: Migration) -> None:
    try:
        for statement in _statements(migration.sql):
            conn.execute(statement)
        conn.execute(
            "INSERT INTO schema_migrations (version, name, checksum, applied_at)"
            " VALUES (?, ?, ?, ?)",
            (
                migration.version,
                migration.name,
                migration.checksum,
                datetime.now(UTC).isoformat(timespec="microseconds"),
            ),
        )
    except sqlite3.Error as exc:
        raise MigrationError(f"migration {migration.label} failed: {exc}") from exc


def _statements(sql: str) -> Iterator[str]:
    """Split a script into single statements using SQLite's own notion of "complete"."""
    buffer = ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            yield buffer.strip()
            buffer = ""
    if any(part.strip() and not part.strip().startswith("--") for part in buffer.splitlines()):
        raise MigrationError("migration ends with an incomplete statement (missing ';'?)")
