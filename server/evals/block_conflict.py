#!/usr/bin/env python3
"""What contradicts in a 3D cell with no answer: the test and eval side's search (grade3d.region.conflict, #210).

The server's NotSolved names only where the cell is, "cell (x, y) of region (rx, ry) at lat, lon": the search for an
irreducible set of its laws and clearances solves the cell again and again, minutes on a city's cell, and no player
waits for it. This tool poses that cell as the server does, from Earth's map and elevation cache, and names each law
and clearance of the contradiction by its place and its paths:

    python server/evals/block_conflict.py "<the NotSolved's text, or any text naming the cell as it does>" [--cache DIR]
    python server/evals/block_conflict.py --log <a server log or an eval side's view.log> [--out FILE]

Every cell the text names is searched, each once. earth_eval runs it on an after side that stopped at a cell with no
answer (its conflict.log, which the eval's page shows under the error). Online, as earth_view builds: what the cache
lacks is fetched."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.dirname(HERE)


def search(text, cache, out):
    """Write each cell text names and what contradicts in it to out; the number of cells named."""
    # (its own plans and cells, as earth_eval's builds: nothing read from or written to a run's shared caches)
    os.environ.update(BNGE_PLANCACHE="off", BNGE_BLOCKCACHE="off")
    sys.path.insert(0, SERVER)
    import blockworker
    from grade3d import region
    cells = region.where_of(text)
    if not cells:
        return 0
    if getattr(blockworker, "_s", None) is None:
        blockworker._s = blockworker._State(cache, False, True, True, True, False)
        blockworker._s.anchor(1, *cells[0][2])
    for rg, (x, y), (la, lo) in cells:
        pl = blockworker._s.plan_store.planner(rg)
        named = region.conflict(pl, cx, cy)
        head = region.where(pl, cx, cy)
        if named:
            out.write("%s: these cannot hold together with the map's joins:\n  %s\n" % (head, "\n  ".join(named)))
        else:
            out.write("%s: solved here, no contradiction (the map or the elevation read differ from the run's)\n" % head)
        out.flush()
    return len(cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("text", nargs="?", default="", help="text naming the cell(s), as a NotSolved does")
    ap.add_argument("--log", help="read the text from this file (a server log, an eval side's view.log)")
    ap.add_argument("--out", help="write here (default: the console)")
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "beamng-earth"))
    a = ap.parse_args()
    text = a.text
    if a.log:
        with open(a.log, encoding="utf-8", errors="replace") as f:
            text += "\n" + f.read()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as out:
            n = search(text, a.cache, out)
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        n = search(text, a.cache, sys.stdout)
    if not n:
        print("no cell named (expected: \"cell (x, y) of region (rx, ry) at lat, lon\")", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
