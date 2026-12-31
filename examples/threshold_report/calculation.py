"""Compare two alert policies against the same saved predictions."""

from random import Random


def calculate(batch: dict[str, list[list[float]]]) -> dict[str, dict[str, int]]:
    """Count errors and compare costs by resampling whole shipments."""
    rows = batch["rows"]
    report: dict[str, dict[str, int]] = {}
    costs = []
    for threshold in (0.5, 0.8):
        alarms = [score >= threshold and late == 0 for score, late in rows]
        misses = [score < threshold and late == 1 for score, late in rows]
        report[str(threshold)] = {"false_alarms": sum(alarms), "misses": sum(misses)}
        # In this example, missing a late shipment costs four false alarms.
        costs.append([alarm + 4 * miss for alarm, miss in zip(alarms, misses)])

    # Paired bootstrap. Both policies see exactly the same resampled rows.
    differences = [a - b for a, b in zip(*costs)]
    rng = Random(42)
    wins = {"0.5": 0, "0.8": 0, "tie": 0}
    for _ in range(10_000):
        delta = sum(rng.choices(differences, k=len(rows)))
        if delta == 0:
            wins["tie"] += 1
        else:
            wins["0.5" if delta < 0 else "0.8"] += 1
    report["lower_cost_counts"] = wins
    return report
