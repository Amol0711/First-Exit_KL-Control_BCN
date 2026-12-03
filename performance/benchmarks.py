"""Inspect archived observations or run the all-state and single-start benchmarks."""

import argparse
import csv
import gc
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
METHODS = {"t_lgl": ("U-SP", "C-SP", "FV"), "cyclin_mutant": ("U-SP", "C-SP", "C-KL-MODE", "TW-DP-H")}
QUERY_METHODS = ("Gao", "Forward")
PHASES = ("setup", "model", "build", "basin", "reference", "solve", "recover", "verify", "other", "total")
FIELDS = ("network", "budget", "method", "start_stp", "trial") + tuple(f"{p}_ns" for p in PHASES)
DATA = HERE / "timings.csv"


def experiments():
    for network, methods in METHODS.items():
        for budget in (1, 2):
            for method in methods:
                yield (network, budget, method, "")
            if network == "t_lgl":
                for start, method in itertools.product((58834, 50642), QUERY_METHODS):
                    yield (network, budget, method, str(start))


def statistics_by_experiment(stream, count):
    groups = {cell: [] for cell in experiments()}
    for record in csv.DictReader(stream):
        cell = (record["network"], int(record["budget"]), record["method"], record["start_stp"])
        if cell not in groups:
            raise ValueError(f"Unknown experiment {cell}.")
        times = {p:int(record[f"{p}_ns"]) for p in PHASES}
        if min(times.values()) < 0 or sum(times[p] for p in PHASES[:-1]) != times["total"]:
            raise ValueError(f"Inconsistent phase durations in {cell}.")
        groups[cell].append((int(record["trial"]), times))
    summaries = []
    for cell, rows in groups.items():
        if sorted(i for i, _ in rows) != list(range(1, count+1)):
            raise ValueError(f"Unexpected trial indices for {cell}.")
        stats = {}
        for p in PHASES:
            values = [r[p] for _, r in rows]
            if count == 1:
                stats[p] = [values[0]] * 3
            else:
                stats[p] = statistics.quantiles(values, n=4, method="inclusive")
        net, budget, method, start = cell
        summaries.append({"network":net,"budget":budget,"method":method,"start_stp":start or None,
                          "trials":count,"median_ms":{p:q[1]/1e6 for p,q in stats.items()},
                          "total_quartiles_ms":[q/1e6 for q in stats["total"]]})
    return summaries


def timed_trial(cell):
    net, budget, method, start = cell
    if net == "t_lgl":
        begin = perf_counter_ns()
        import tlgl
        imported = perf_counter_ns()
        model = tlgl.load_benchmark()
        ready = perf_counter_ns()
        if start:
            result, spans, _ = tlgl.run_query(model, method.lower(), budget, tlgl.from_stp_index(int(start)))
            finished = perf_counter_ns()
            if result["value"] != 3 or len(result["states"]) != 3 or sum(m.bit_count() for m in result["masks"]) != 1:
                raise ArithmeticError("Unexpected optimal single-start intervention.")
            result = {**result, "path_stp":[tlgl.stp_index(s) for s in result["states"]]}
        else:
            result, spans, finished = tlgl.run_all(model, method, budget)
        spans.update(setup=imported-begin, model=ready-imported)
        spans["other"] = finished-begin-sum(spans.values())
        spans["total"] = finished-begin
    else:
        import nine_node
        gc.collect()
        result, phases = nine_node.run_trial(budget, method)
        trans = {"model":"model_validation_ns","build":"graph_build_ns","basin":"basin_ns",
                 "reference":"reference_ns","solve":"solve_ns","recover":"recovery_ns",
                 "verify":"properness_ns","total":"total_no_diagnostic_ns"}
        spans = {p:phases[key] for p,key in trans.items()}
    times = {f"{p}_ns":spans.get(p,0) for p in PHASES}
    return {"numerical_result":result, "timings":times}


def worker(cell, repeats):
    # Use a single allowed CPU when the operating system supports affinity.
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        cpus = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {max(cpus)})
    print(json.dumps([timed_trial(cell) for _ in range(repeats)], allow_nan=False))


def launch(cell, repeats=1):
    command = [sys.executable, "-B", __file__, "_worker", json.dumps(cell), str(repeats)]
    env = {**os.environ, "PYTHONHASHSEED":"0"}
    return json.loads(subprocess.check_output(command, env=env, text=True))


def verify():
    import tlgl
    print(json.dumps(tlgl.autonomous_basins(tlgl.load_benchmark()), sort_keys=True))
    for cell in experiments():
        output, = launch(cell)
        print(json.dumps({"experiment":cell, **output["numerical_result"]},sort_keys=True), flush=True)


def measure(path, trials, warmups):
    if trials < 1 or warmups < 0:
        raise ValueError("Use at least one measured trial and a nonnegative warm-up count.")
    if path.exists():
        raise FileExistsError(f"Supply a new output path: {path}")
    cells = list(experiments())
    with path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, FIELDS)
        writer.writeheader()
        def save(cell, index, result):
            writer.writerow(dict(zip(FIELDS[:4],cell), trial=index, **result["timings"]))
            fp.flush()
        rng = random.Random(261130107)
        tlgl_cells = [cell for cell in cells if cell[0] == "t_lgl"]
        for round_number in range(-warmups+1, trials+1):
            order = tlgl_cells.copy()
            rng.shuffle(order)
            for cell in order:
                row, = launch(cell)
                if round_number > 0:
                    save(cell, round_number, row)
        for cell in cells:
            if cell[0] == "cyclin_mutant":
                runs = launch(cell, warmups + trials)
                for trial, output in enumerate(runs[warmups:], 1):
                    save(cell, trial, output)
    with path.open(newline="") as stream:
        return statistics_by_experiment(stream, trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    commands.add_parser("verify", help="Run every solver and verify the physical feedback.")
    report = commands.add_parser("summarize", help="Summarize each measured phase and total.")
    report.add_argument("file", type=Path, nargs="?", default=DATA)
    report.add_argument("--trials", type=int, default=10)
    bench = commands.add_parser("measure",help="Repeat the timed experiments in independent worker processes.")
    bench.add_argument("output",type=Path,help="CSV path for the new observations")
    bench.add_argument("--trials", type=int,default=10)
    bench.add_argument("--warmups",type=int,default=3)
    args=parser.parse_args()
    if args.mode=="verify":
        verify()
    elif args.mode=="summarize":
        with args.file.open(newline="") as stream:
            print(json.dumps(statistics_by_experiment(stream,args.trials),indent=2))
    else:
        print(json.dumps(measure(args.output,args.trials,args.warmups),indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        worker(tuple(json.loads(sys.argv[2])),int(sys.argv[3]))
    else:
        main()
