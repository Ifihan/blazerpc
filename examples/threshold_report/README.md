# Compare two alert thresholds after the model stops

If you alert at 80% risk instead of 50%, how many false alarms do you avoid?
How many late shipments do you miss? Capture each prediction once so both
policies see the same scores, even if the deployed model changes.

From the repository root, start the toy logistic model on localhost.

```sh
uv run --python 3.11 blaze serve examples.threshold_report.app:app --host 127.0.0.1
```

In a second terminal, run the comparison from the repository root. If you
want to stop the server before calculating the report, skip to
[saving a batch](#save-a-batch-for-another-process) instead. Both examples
use one `BlazeClient` with the model's registry for all eight unary calls.
The model only receives the time spent waiting. The true outcomes stay on
the client.

```sh
uv run --python 3.11 python -m examples.threshold_report.client
```

The shipment that waited 30 minutes arrived on time. Its score is exactly
0.5. An alert fires at or above the threshold, so the first policy counts
a false alarm. The second policy lets this shipment through.

| Alert threshold | False alarms | Misses | Cost at four units per miss and one per false alarm |
| --- | ---: | ---: | ---: |
| 0.5 | 2 | 1 | 6 |
| 0.8 | 0 | 2 | 8 |

The higher threshold avoids two false alarms and misses one more late
shipment. Under this cost assumption the lower threshold wins on the sample.
`lower_cost_counts` shows how often each policy wins or ties when resampling
the same rows with replacement. Eight synthetic rows illustrate the method.
Use held-out data and your own costs to choose a real threshold.

The integration test starts its own server, closes it and checks both
policies without a queue.

```sh
uv run --python 3.11 --extra dev pytest tests/integration/test_threshold_report.py -v
```

## Save a batch for another process

The local comparison is enough for these eight shipments. If you need
to close the terminal first, save the scores so a separate process can
run the same 10,000 resamples. After the save, you can restart the
calculation without asking the model for new predictions.

This optional step uses the SQLite worker from the Primitive Systems
[Python examples](https://github.com/primitivesystemsdev/examples/tree/python-worker-e1844525/python).
Use one local operator, one worker and CPython 3.11 or newer. Keep the model
running for the capture. Start in the repository root in Bash or Zsh.
Use a new private directory on persistent storage and stop on any error.
Keep the Python path and directory printed below for recovery.

```sh
python_bin="$(uv run --python 3.11 python -c 'import sys; print(sys.executable)')"
printf '%s\n' "$python_bin"
example="$PWD/examples/threshold_report"
demo="$(mktemp -d "$HOME/blaze-report.XXXXXXXX")" && cd "$demo" && pwd
```

Check that the path is the new directory. Keep this path to reopen the
report after a restart. Verify the download before generating the worker.

```sh
wheel=primitive_fastapi_forecast_demo-0.0.13-py3-none-any.whl
curl -fLO "https://github.com/primitivesystemsdev/examples/releases/download/python-worker-e1844525/$wheel" &&
printf '%s  %s\n' '61d8450cb689f45f111d166f6af15e0866cffdbed8e57ef996a194d2d2c39147' "$wheel" |
  shasum -a 256 -c - &&
  env -u PYTHONHOME PYTHONPATH="./$wheel" "$python_bin" -BPS -c 'from first_worker.scaffold import main; main()' report_jobs --app-jobs
```

Review the generated worker. Replace the sample calculation in this new
directory before creating the queue. Keep the generated license in place.

```sh
cp "$example/calculation.py" report_jobs/calculation.py &&
  cp "$example/app.py" "$example/save.py" . &&
  "$python_bin" -m report_jobs init "$PWD/scores.sqlite" &&
  "$python_bin" save.py capture
```

Wait for `pending`, then stop the model with Ctrl+C in the first terminal.
In the second terminal, run the worker once and read the saved answer.

```sh
"$python_bin" -m report_jobs work "$PWD/scores.sqlite"
"$python_bin" save.py read
```

If interrupted, return to the original directory. Set `python_bin` to the
saved interpreter path and run `"$python_bin" save.py read` first.
For a pending receipt, first check that the old worker stopped. Then run
the original worker with the same calculation. A `succeeded` receipt already
contains the result. If the queue is missing, restore the original file.
Never run `init` as a recovery step.
Before the first commit, a failed batch can require fresh inference calls.
