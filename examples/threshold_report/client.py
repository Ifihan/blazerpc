"""Compare two thresholds after closing the gRPC client."""

import asyncio
import json

from examples.threshold_report.app import capture
from examples.threshold_report.calculation import calculate

if __name__ == "__main__":
    batch = asyncio.run(capture())
    print(json.dumps(calculate(batch), indent=2))
