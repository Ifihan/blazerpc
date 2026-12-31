"""Score eight synthetic shipments with one gRPC client."""

import asyncio
import math

from blazerpc import BlazeApp, BlazeClient

app = BlazeApp(name="shipment-risk", enable_batching=False)
# Minutes waiting for dispatch and whether the shipment eventually arrived late.
SHIPMENTS = ((10, 0), (18, 0), (25, 1), (30, 0), (35, 1), (40, 0), (45, 1), (50, 1))


@app.model("risk")
def risk(minutes: float) -> float:
    """Return a toy logistic score for minutes waiting at the depot."""
    return 1 / (1 + math.exp((30 - minutes) / 10))


async def capture(port: int = 50051) -> dict[str, list[list[float]]]:
    """Collect a complete set of scores before handing off any work."""
    rows = []
    async with BlazeClient("127.0.0.1", port, registry=app.registry) as client:
        for minutes, late in SHIPMENTS:
            score = await asyncio.wait_for(
                client.predict("risk", minutes=float(minutes)), timeout=5
            )
            if not 0 <= score <= 1:
                raise ValueError("Invalid risk score")
            rows.append([score, late])
    return {"rows": rows}
