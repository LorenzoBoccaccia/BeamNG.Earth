"""server/evals/build_log.py: a build's log lines with the clock and the fetching time so far."""
import io
import logging
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
import build_log  # noqa: E402
import earth_eval  # noqa: E402
import netfetch  # noqa: E402


def test_requests_side_by_side_count_once():
    now = [0.0]
    f = build_log.Fetching(lambda: now[0])
    with f.request():
        now[0] = 2.0
        with f.request():
            now[0] = 3.0
        assert f.seconds() == 3.0       # (one still under way)
        now[0] = 5.0
    now[0] = 50.0
    with pytest.raises(OSError):        # (a failed one took its time too)
        with f.request():
            now[0] = 51.0
            raise OSError
    now[0] = 90.0
    assert f.seconds() == 6.0


def test_the_lines_of_a_build(monkeypatch, capsys):
    out, asked = io.StringIO(), []
    root, build = logging.getLogger(), logging.getLogger(build_log.BUILD)
    monkeypatch.setattr(root, "handlers", [logging.StreamHandler(out)])
    monkeypatch.setattr(build, "level", build.level)
    monkeypatch.setattr(netfetch.Fetcher, "_get", lambda self, url, kind="demand": asked.append((url, kind)) or "answer")
    log = build_log.start()
    try:
        assert netfetch.Fetcher.__new__(netfetch.Fetcher)._get("u", kind="k") == "answer" and asked == [("u", "k")]
        build.info("grading: road laws of a cell, 1.5 s")
        log("block built")
    finally:
        build.setLevel(logging.NOTSET)
    head = r"\d\d:\d\d:\d\d \[fetching \d+\.\d s\] "
    assert re.fullmatch(head + r"INFO earthd\.grading: grading: road laws of a cell, 1\.5 s\n", out.getvalue())
    assert re.fullmatch(head + r"block built\n", capsys.readouterr().out)
    # (what earth_eval adds up of a view.log still reads its lines)
    assert earth_eval.SOLVER_LINES[0][0].search(out.getvalue().rstrip()).group(1) == "1.5"
