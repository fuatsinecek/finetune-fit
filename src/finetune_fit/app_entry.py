from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path


def _ensure_std_streams() -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


if __name__ == "__main__":
    _ensure_std_streams()
    try:
        from finetune_fit.cli import main

        if len(sys.argv) <= 1:
            raise SystemExit(main(["--desktop"]))
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        crash_file = Path(tempfile.gettempdir()) / "finetune-fit-crash.log"
        crash_file.write_text(traceback.format_exc(), encoding="utf-8")
        raise
