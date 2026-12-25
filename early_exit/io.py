"""Small, dependency-free cache and JSONL helpers."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import tempfile
from typing import Any, Iterable, Iterator, Union


def atomic_write_text(path: Union[str, Path], text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path: Union[str, Path], value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def read_json(path: Union[str, Path], default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Union[str, Path], rows: Iterable[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    atomic_write_text(path, text)


def append_jsonl(path: Union[str, Path], row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Union[str, Path]) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc


def config_hash(config: Any) -> str:
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def unique_rows(rows, key="question_id"):
    result = {}
    for row in rows:
        value = str(row[key])
        if row[key] is None or not value or value in result:
            raise ValueError(f"Missing or duplicate {key}: {value}")
        result[value] = row
    return result


def checked_model_dtype(rows):
    """Return the one actual model dtype in a cache, or None for an empty cache."""
    expected = None
    for row in rows:
        dtype = row.get("model_dtype")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError(f"Missing model_dtype for {row['question_id']}")
        if expected is not None and dtype != expected:
            raise ValueError(f"Mixed model_dtype for {row['question_id']}: {dtype} vs {expected}")
        expected = dtype
    return expected


def pending_rows(rows, out_path, keys, resume):
    """Return pending and cached rows without touching output before dtype checks."""
    done = unique_rows(read_jsonl(out_path)) if resume else {}
    for qid, row in done.items():
        if qid not in keys or row.get("cache_key") != keys[qid]:
            raise ValueError(f"Incompatible cache for {qid}. Use a new output path or --no-resume.")
    return [row for qid, row in rows.items() if qid not in done], done
