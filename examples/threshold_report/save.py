"""Save one report or reopen its receipt without repeating inference."""

import argparse
import asyncio
from pathlib import Path

from app import capture
from report_jobs.jobs import Jobs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "read"])
    args = parser.parse_args()
    jobs = Jobs(Path(__file__).with_name("scores.sqlite").resolve())
    # One local operator, one fixed sample. Reopen before contacting the server.
    receipt = jobs.read(1, "dispatch")
    if receipt is None:
        if args.action == "read":
            raise SystemExit("No dispatch receipt in this queue.")
        receipt = jobs.submit(1, "dispatch", asyncio.run(capture()))
    print(receipt)
