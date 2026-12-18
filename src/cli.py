import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class RunOptions:
    output_path: Path
    checkpoint_path: Path
    max_rows: int | None
    resume: bool
    replace_existing: bool


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_cli_args(default_output_dir: Path, default_max_rows: int, argv: Sequence[str] | None = None) -> RunOptions:
    parser = argparse.ArgumentParser(description="Run Japanese audio speaker diarization and export Parquet.")
    parser.add_argument("--max-rows", type=_positive_int, help=f"Number of source rows to consider (default: {default_max_rows:,} for a new run)")
    parser.add_argument("--output", type=Path, help="Parquet output path (default: outputs/diarization-<id>.parquet)")
    parser.add_argument("--resume", type=Path, help="Checkpoint .sqlite3 file or its corresponding .parquet path")
    args = parser.parse_args(argv)

    checkpoint_path = None
    if args.resume is not None:
        resume_path = args.resume.resolve()
        if resume_path.suffix == ".sqlite3":
            checkpoint_path = resume_path
            default_output = resume_path.with_suffix("")
            if default_output.suffix != ".parquet":
                default_output = default_output.with_suffix(".parquet")
        else:
            default_output = resume_path
            checkpoint_path = resume_path.with_suffix(resume_path.suffix + ".sqlite3")
    else:
        default_output = default_output_dir / f"diarization-{uuid4().hex[:12]}.parquet"

    output_path = args.output.resolve() if args.output is not None else default_output
    if output_path.suffix != ".parquet":
        parser.error("--output must end in .parquet")

    resume = checkpoint_path is not None
    if checkpoint_path is None:
        checkpoint_path = output_path.with_suffix(".parquet.sqlite3")
    return RunOptions(
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        max_rows=args.max_rows if resume else args.max_rows or default_max_rows,
        resume=resume,
        replace_existing=resume and output_path == default_output,
    )
