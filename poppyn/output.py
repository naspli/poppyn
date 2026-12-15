"""Publish a map directory without touching unrelated files."""

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .render import MAP_FILENAME


def check_output(output):
    """Reject an output path that holds anything but a Poppyn map."""
    if output.exists() and (not output.is_dir() or any(
            item.name != MAP_FILENAME for item in output.iterdir())):
        raise ValueError(f"output must be empty or an existing Poppyn map directory: {output}")


@contextmanager
def staged_output(output):
    """Yield a staging directory that replaces `output` when the block succeeds."""
    check_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        staged.mkdir()
        yield staged
        if output.exists():
            shutil.rmtree(output)
        staged.rename(output)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
