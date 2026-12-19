import asyncio
import sys
from pathlib import Path
from sqlite3 import DatabaseError

from src.cli import parse_cli_args
from src.runner import run_diarization

MAX_INPUT_ROWS = 1000_000
PROJECT_DIR = Path(__file__).resolve().parent


def main() -> None:
    options = parse_cli_args(PROJECT_DIR / "outputs", MAX_INPUT_ROWS)
    try:
        path = asyncio.run(
            run_diarization(
                PROJECT_DIR / ".env",
                options.output_path,
                options.checkpoint_path,
                options.max_rows,
                resume=options.resume,
                replace_existing=options.replace_existing,
            )
        )
    except BlockingIOError as error:
        raise SystemExit(f"Checkpoint is already in use: {options.checkpoint_path} ({error})") from error
    except (DatabaseError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    except KeyboardInterrupt:
        print(f"Interrupted. Resume with --resume {str(options.checkpoint_path)!r}", file=sys.stderr)
        raise SystemExit(130) from None
    print(path)


if __name__ == "__main__":
    main()
