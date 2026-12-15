"""Reject derivative destinations which identify protected source media."""
from __future__ import annotations

import os


def _canonical(path):
    path = os.fsdecode(path)
    if os.name == "nt":
        # Extended-length and ordinary Win32 spellings can identify the same file.
        if path[:8].lower() == "\\\\?\\unc\\":
            path = "\\\\" + path[8:]
        elif path.startswith("\\\\?\\"):
            path = path[4:]
    return os.path.normcase(os.path.realpath(os.path.abspath(os.path.expanduser(path))))


def same_path(first, second):
    """Compare normalized paths, including existing symlinks and hardlinks."""
    if _canonical(first) == _canonical(second):
        return True
    try:
        return os.path.samefile(first, second)
    except (OSError, ValueError):
        return False


def assert_distinct_output(source, output):
    """Raise ValueError before writing when output aliases protected source."""
    if same_path(source, output):
        raise ValueError(f"output must not overwrite source media: {output}")


def assert_unique_outputs(paths, kind="filenames"):
    """Reject path and existing-file aliases with one identity lookup per output."""
    canonical_paths, file_ids = set(), set()
    for path in paths:
        canonical = _canonical(path)
        try:
            stat = os.stat(path)
            file_id = (stat.st_dev, stat.st_ino) if stat.st_ino else None
        except (OSError, ValueError):
            file_id = None
        if canonical in canonical_paths or (file_id is not None and file_id in file_ids):
            raise ValueError(f"conflicting output {kind}: {path}")
        canonical_paths.add(canonical)
        if file_id is not None:
            file_ids.add(file_id)
