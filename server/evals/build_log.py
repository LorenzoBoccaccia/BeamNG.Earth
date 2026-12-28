"""What an eval's build writes in its view.log as it goes, so that a slow or a stopped one shows where its time went (#1039).

    log = build_log.start()         after the tree is on sys.path: the build's own log lines too (earthd.grading's INFO: each 3D
                                    solve and each cell's plans as they end), log(msg) for the caller's

Every line starts with the clock and the seconds of the build so far with a request for map or terrain data under way:

    09:41:07 [fetching 12.3 s] INFO earthd.grading: grading: 3D solve of ... : 22.5 s, ...
"""
import contextlib
import functools
import logging
import threading
import time

BUILD = "earthd.grading"        # the logger whose INFO lines say which stage of a build ended


class Fetching:
    """The time with a request under way: requests side by side count once."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.lock, self.n, self.since, self.done = clock, threading.Lock(), 0, 0.0, 0.0

    @contextlib.contextmanager
    def request(self):
        with self.lock:
            if not self.n:
                self.since = self.clock()
            self.n += 1
        try:
            yield
        finally:
            with self.lock:
                self.n -= 1
                if not self.n:
                    self.done += self.clock() - self.since

    def seconds(self):
        with self.lock:
            return self.done + (self.clock() - self.since if self.n else 0.0)


class _Lines(logging.Formatter):
    def __init__(self, fetching):
        super().__init__("%(levelname)s %(name)s: %(message)s")
        self.fetching = fetching

    def format(self, record):
        return _line(self.fetching, super().format(record))


def _line(fetching, text):
    return f"{time.strftime('%H:%M:%S')} [fetching {fetching.seconds():.1f} s] {text}"


def start():
    """The module's docstring. A request is one of netfetch.Fetcher's, its waits for its host's turn and its retries with it."""
    import netfetch
    fetching, get = Fetching(), netfetch.Fetcher._get

    @functools.wraps(get)
    def timed(*args, **kwargs):
        with fetching.request():
            return get(*args, **kwargs)
    netfetch.Fetcher._get = timed
    for h in logging.getLogger().handlers:
        h.setFormatter(_Lines(fetching))
    logging.getLogger(BUILD).setLevel(logging.INFO)
    return lambda msg: print(_line(fetching, msg), flush=True)
