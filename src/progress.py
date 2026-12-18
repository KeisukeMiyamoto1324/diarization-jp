from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn


class DiarizationProgress(Progress):
    def __init__(self, total_rows: int, *, successful: int = 0, skipped: int = 0) -> None:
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
        self._successful = successful
        self._skipped = skipped
        self._task = self.add_task("話者識別", total=total_rows, completed=successful + skipped, successful=successful, skipped=skipped)

    def skip(self, count: int) -> None:
        self._skipped += count
        self.update(self._task, advance=count, skipped=self._skipped)

    def success(self) -> None:
        self._successful += 1
        self.update(self._task, advance=1, successful=self._successful)

    def finish(self) -> None:
        self.update(self._task, total=self._successful + self._skipped, description="完了", refresh=True)
