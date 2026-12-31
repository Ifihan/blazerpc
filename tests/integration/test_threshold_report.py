"""Exercise a real unary model, then evaluate its predictions offline."""

import json

import pytest
from grpclib.server import Server

from blazerpc.codegen.servicer import build_servicer
from blazerpc.server.grpc import RawCodec
from examples.threshold_report.app import app, capture
from examples.threshold_report.calculation import calculate


@pytest.mark.asyncio
async def test_report_after_shutdown() -> None:
    """An exact threshold match must raise an alert, even on replay."""
    server = Server([build_servicer(app.registry)], codec=RawCodec())
    await server.start("127.0.0.1", 0)
    try:
        port = server._server.sockets[0].getsockname()[1]
        batch = await capture(port)
    finally:
        server.close()
        await server.wait_closed()

    assert len(batch["rows"]) == 8
    assert batch["rows"][3] == [0.5, 0]
    # A separate worker gets JSON values after the client has exited.
    report = calculate(json.loads(json.dumps(batch, allow_nan=False)))
    assert report["0.5"] == {"false_alarms": 2, "misses": 1}
    assert report["0.8"] == {"false_alarms": 0, "misses": 2}
    assert sum(report["lower_cost_counts"].values()) == 10_000
    assert calculate(batch) == report
