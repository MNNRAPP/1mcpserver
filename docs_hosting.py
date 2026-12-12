import mimetypes
import os
import stat
from pathlib import Path

from starlette.responses import PlainTextResponse, Response, StreamingResponse

_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
# Every component is opened relative to the already-open parent without
# following symlinks, so the file that is served is the one that was reached
# inside the docs directory; nothing is looked up by path a second time.
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | _CLOEXEC
_CHUNK_SIZE = 64 * 1024


def _not_found() -> Response:
    return PlainTextResponse("Not Found", status_code=404)


def _open_inside(docs_dir: Path, parts: list[str]) -> int | None:
    try:
        dir_fd = os.open(docs_dir, os.O_RDONLY | os.O_DIRECTORY | _CLOEXEC)
    except OSError:
        return None
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, _DIR_FLAGS, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        return os.open(parts[-1], _FILE_FLAGS, dir_fd=dir_fd)
    except (OSError, ValueError):
        return None
    finally:
        os.close(dir_fd)


def _read_file(f, size: int):
    with f:
        remaining = size
        while remaining > 0:
            chunk = f.read(min(_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def serve_docs_file(docs_dir: Path, rel_path: str) -> Response:
    """Serve `rel_path` only if it names a regular file inside `docs_dir`."""
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return _not_found()

    fd = _open_inside(docs_dir, parts)
    if fd is None:
        return _not_found()
    try:
        st = os.fstat(fd)
    except OSError:
        os.close(fd)
        return _not_found()
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        return _not_found()

    headers = {"content-length": str(st.st_size)}
    if parts[0] == "_next":
        headers["Cache-Control"] = "public, max-age=31536000, immutable"
    media_type = mimetypes.guess_type(parts[-1])[0] or "application/octet-stream"
    body = _read_file(os.fdopen(fd, "rb"), st.st_size)
    return StreamingResponse(body, media_type=media_type, headers=headers)
