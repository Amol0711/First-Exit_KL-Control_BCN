# First-exit control of Boolean networks

These simulations evaluate the cost of flipping nodes before a synchronous Boolean update. They compare optimal first-exit feedback with the feedback obtained by selecting a most probable successor under a Kullback–Leibler (KL) control law. Each run checks the selected flips on the original network.

Use Python 3.12 or 3.13 to reproduce the seeded floating-point traces. The recovery and sampling simulations require `mpmath` for interval arithmetic. The timing and arabinose benchmarks use the Python standard library. Run the commands from this directory.

```sh
python -m pip install mpmath==1.3.0
```

| Computation | Command |
| --- | --- |
| Enumerate flip actions, compare raw and compressed values, and check target entry, cost, and the nine-node activity trajectories | `python -B recovery/deterministic.py` |
| Repeat five passive-sampling runs on each of two networks and check the endpoint decisions | `python -B recovery/sampling.py` |
| Solve the 512-state arabinose operon and check discounted policy iteration against minimum first-entry times | `python -B comparisons/arabinose.py` |
| Solve the 16-node and nine-node benchmarks, including the two single-start queries at both flip budgets | `python -B performance/benchmarks.py verify` |
| Calculate medians and quartiles from the recorded timings | `python -B performance/benchmarks.py summarize` |

The commands print numerical results to standard output. To inspect individual decisions, append `--decisions decisions.csv` to the deterministic command. To save every scheduled residual check, append `--history history.csv` to the sampling command. The two- and three-node sampling models are `and_gate` and `shift_or`. Seeds 1101–1105 are reused for each model.

## Timing measurements

`performance/timings.csv` contains ten measured trials for each of 22 combinations of network, method, flip budget and starting condition. Durations are in nanoseconds. The summary reports milliseconds and computes each median from its own observations. The quartiles use linear interpolation at the 25th and 75th percentiles.

To collect new measurements, use a new filename. The default is three warm-ups followed by ten measured trials per condition. Wall-clock timings depend on the machine, interpreter and system load.

```sh
python -B performance/benchmarks.py measure local_timings.csv
```
