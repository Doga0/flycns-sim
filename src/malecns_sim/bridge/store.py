"""Small atomic artifact writer shared by bridge builds and offline replays."""

import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def stage_output(output: Path):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f".{output.name}-{uuid4().hex}"
    stage.mkdir()
    completed = False
    try:
        yield stage
        completed = True
        for attempt in range(5):
            try:
                stage.rename(output)
                break
            except PermissionError as exc:
                if attempt == 4:
                    raise PermissionError(
                        f"Could not publish output; completed artifacts retained at {stage}"
                    ) from exc
                time.sleep(0.2)
    finally:
        if not completed and stage.exists() and stage.resolve().parent == output.parent:
            shutil.rmtree(stage)
