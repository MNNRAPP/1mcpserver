from fastapi.responses import FileResponse
from starlette.types import Receive, Scope, Send

_IGNORED_REQUEST_HEADERS = {b"range", b"if-range"}


class FullFileResponse(FileResponse):
    """FileResponse that always sends the whole file.

    Starlette's Range parsing is quadratic in the number of ranges (< 0.49.1),
    so a single public request could pin the event loop. The documentation
    files are small, so byte ranges are not offered at all.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.headers["accept-ranges"] = "none"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = [
            (name, value)
            for name, value in scope.get("headers", [])
            if name.lower() not in _IGNORED_REQUEST_HEADERS
        ]
        await super().__call__({**scope, "headers": headers}, receive, send)
