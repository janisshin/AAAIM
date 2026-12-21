"""Wait for both already-running ledgers and generate the authorized report."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import time

from evaluate_local import write_reports
from execute_local import OUT, PINS
from render_results import render


def complete(path):
    if not path.is_file():
        return False
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        count = db.execute("SELECT count(*), count(payload) FROM results").fetchone()
        ended = db.execute("SELECT finished FROM sessions ORDER BY started DESC LIMIT 1").fetchone()
        return count == (110, 110) and ended is not None and ended[0] is not None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    args = parser.parse_args()
    while not all(complete(OUT / f"{key}.sqlite") for key in PINS):
        time.sleep(30)
    write_reports(args.primary.resolve())
    render()
    print("Both local ledgers sealed and reports generated.", flush=True)

