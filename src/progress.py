from collections.abc import AsyncIterable, AsyncIterator

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from .diarization import DiarizedAudio


class DiarizationProgress(Progress):
    def __init__(self, total_rows: int) -> None:
        super().__init__(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TextColumn("成功 {task.fields[successful]:,} / スキップ {task.fields[skipped]:,}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=Console(stderr=True),
            refresh_per_second=4,
        )
        self._successful = 0
        self._skipped = 0
        self._task = self.add_task("話者識別", total=total_rows, successful=0, skipped=0)

    def skip(self, count: int) -> None:
        self._skipped += count
        self.update(self._task, advance=count, skipped=self._skipped)

    async def track_results(self, results: AsyncIterable[DiarizedAudio]) -> AsyncIterator[DiarizedAudio]:
        async for result in results:
            yield result
            self._successful += 1
            self.update(self._task, advance=1, successful=self._successful)

    def finish(self) -> None:
        self.update(self._task, total=self._successful + self._skipped, description="完了", refresh=True)
