import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import islice
from pathlib import Path

from .dataset import AudioRecord
from .diarization import DiarizedAudio
from .output import result_row

CHECKPOINT_BATCH_SIZE = 128


class Checkpoint:
    def __init__(self, connection: sqlite3.Connection, row_limit: int | None, *, resume: bool) -> None:
        self._connection = connection
        if resume:
            revision, previous_limit = connection.execute("SELECT revision, row_limit FROM run WHERE id = 1").fetchone()
            self.revision: str | None = revision
            self.row_limit: int = previous_limit if row_limit is None else row_limit
            with connection:
                connection.execute("UPDATE run SET row_limit = ? WHERE id = 1", (self.row_limit,))
        else:
            assert row_limit is not None
            self.revision = None
            self.row_limit = row_limit
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("CREATE TABLE run (id INTEGER PRIMARY KEY, revision TEXT, row_limit INTEGER NOT NULL)")
                connection.execute("CREATE TABLE completed (source_row INTEGER PRIMARY KEY, output_json TEXT)")
                connection.execute("INSERT INTO run VALUES (1, NULL, ?)", (self.row_limit,))

        self._completed: set[int] = set()
        self.successful = 0
        for source_row, successful in connection.execute("SELECT source_row, output_json IS NOT NULL FROM completed WHERE source_row < ?", (self.row_limit,)):
            self._completed.add(source_row)
            self.successful += successful
        self.skipped = len(self._completed) - self.successful
        self._in_flight: dict[int, int] = {}
        self._pending: list[tuple[int, str | None]] = []

    def bind_revision(self, revision: str) -> None:
        if self.revision is not None and self.revision != revision:
            raise ValueError(f"Checkpoint belongs to dataset revision {self.revision}, received {revision}")
        with self._connection:
            self._connection.execute("UPDATE run SET revision = ? WHERE id = 1", (revision,))
        self.revision = revision

    def remaining_records(self, records: Iterable[AudioRecord]) -> Iterator[AudioRecord]:
        for source_row, record in enumerate(islice(records, self.row_limit)):
            if source_row not in self._completed:
                self._in_flight[id(record)] = source_row
                yield record

    def skip(self, record: AudioRecord) -> None:
        self._record(record, None)

    def save(self, result: DiarizedAudio) -> None:
        self._record(result.record, json.dumps(result_row(result), ensure_ascii=False))

    def _record(self, record: AudioRecord, payload: str | None) -> None:
        self._pending.append((self._in_flight.pop(id(record)), payload))
        if len(self._pending) == CHECKPOINT_BATCH_SIZE:
            self.flush()

    def flush(self) -> None:
        if self._pending:
            with self._connection:
                self._connection.executemany("INSERT INTO completed VALUES (?, ?) ON CONFLICT(source_row) DO NOTHING", self._pending)
            self._pending.clear()

    def output_rows(self) -> Iterator[dict[str, str | int | None]]:
        sql = "SELECT output_json FROM completed WHERE source_row < ? AND output_json IS NOT NULL ORDER BY source_row"
        for (payload,) in self._connection.execute(sql, (self.row_limit,)):
            yield json.loads(payload)


@contextmanager
def open_checkpoint(path: Path, row_limit: int | None, *, resume: bool) -> Iterator[Checkpoint]:
    if not resume:
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("r+b" if resume else "x+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        with closing(sqlite3.connect(path)) as connection:
            checkpoint = Checkpoint(connection, row_limit, resume=resume)
            try:
                yield checkpoint
            finally:
                checkpoint.flush()
