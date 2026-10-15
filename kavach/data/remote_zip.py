"""Read files out of a ZIP on a web server without downloading the whole archive.

A ZIP's table of contents (central directory) sits at the end of the file, so
`zipfile` only needs random access. HttpRangeFile provides that over HTTP Range
requests, in blocks small enough to survive servers that drop long connections.
"""
from __future__ import annotations

import io
import threading
import time

import requests

BLOCK = 1 << 20  # 1 MiB per request


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, block: int = BLOCK, retries: int = 30, cache_blocks: int = 64):
        self._local = threading.local()
        self.url = url
        self.block = block
        self.retries = retries
        self.cache: dict[int, bytes] = {}
        self.cache_blocks = cache_blocks
        self.pos = 0
        head = self._get(0, 0)
        self.size = int(head.headers["Content-Range"].split("/")[-1])
        self.bytes_fetched = 0

    @property
    def session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        return self._local.session

    def _get(self, start: int, end: int) -> requests.Response:
        for attempt in range(self.retries):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                if r.status_code == 206:
                    return r
            except requests.RequestException:
                pass
            time.sleep(min(30, 2 + attempt * 2))
        raise IOError(f"range {start}-{end} failed after {self.retries} attempts")

    def _block(self, idx: int) -> bytes:
        if idx not in self.cache:
            start = idx * self.block
            end = min(start + self.block, self.size) - 1
            data = self._get(start, end).content
            self.bytes_fetched += len(data)
            if len(self.cache) >= self.cache_blocks:
                self.cache.pop(next(iter(self.cache)))
            self.cache[idx] = data
        return self.cache[idx]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            idx, off = divmod(self.pos, self.block)
            chunk = self._block(idx)[off: off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)
