"""Passive sampling and interval checks for two finite Boolean networks."""

import argparse
import csv
import json
import math
import random

from mpmath import iv, mp

from deterministic import compress, direct_values, network, raw_rows


TERMINAL = -1
UPDATE_LIMIT = 1_000_000
SCAN_INTERVAL = 1_000
TOLERANCE = 0.001
DECAY = 0.75
MODELS = ("and_gate", "shift_or")
SEEDS = range(1101, 1106)


def probabilities(rows, exponential, number):
    """Normalize the exponential of minus the least flip cost in each row."""
    kernel = {}
    for state, edges in rows.items():
        weights = [exponential(-number(cost) / 10) for _, _, cost in edges]
        total = sum(weights)
        kernel[state] = [(edge[0], weight / total) for edge, weight in zip(edges, weights)]
    return kernel


def simulate(kernel, seed):
    states = sorted(kernel)
    visits = dict.fromkeys(states, 0)
    desirability = dict.fromkeys(states, 1.0)
    desirability[TERMINAL] = 1.0
    state_cost_factor = math.exp(-1)
    rng = random.Random(seed)
    updates = 0
    checks = []
    while updates < UPDATE_LIMIT:
        state = rng.choice(states)
        for _ in range(len(states)):
            draw = rng.random()
            cumulative = 0.0
            for successor, probability in kernel[state]:
                cumulative += probability
                if draw < cumulative:
                    break
            visits[state] += 1
            alpha = visits[state] ** -DECAY
            desirability[state] = (
                (1 - alpha) * desirability[state] + alpha * state_cost_factor * desirability[successor]
            )
            updates += 1
            if updates % SCAN_INTERVAL == 0 or updates == UPDATE_LIMIT:
                residual = max(
                    abs(desirability[x] - state_cost_factor * sum(p * desirability[y] for y, p in kernel[x]))
                    for x in states
                )
                scaled = residual / (1 - state_cost_factor)
                checks.append((updates, scaled))
                if all(visits.values()) and scaled <= TOLERANCE:
                    return desirability, visits, checks, "tolerance"
                if updates == UPDATE_LIMIT:
                    return desirability, visits, checks, "budget"
            if successor == TERMINAL:
                break
            state = successor


def solve_desirability(rows):
    """Solve the linear system independently at high precision."""
    kernel = probabilities(rows, mp.exp, mp.mpf)
    states = sorted(rows)
    position = {x: i for i, x in enumerate(states)}
    matrix = mp.eye(len(states))
    boundary = mp.zeros(len(states), 1)
    for x, edges in kernel.items():
        for y, p in edges:
            coefficient = mp.exp(-1) * p
            if y == TERMINAL:
                boundary[position[x]] += coefficient
            else:
                matrix[position[x], position[y]] -= coefficient
    solution = mp.lu_solve(matrix, boundary)
    return dict(zip(states, solution))


def error_enclosure(kernel, z):
    """Enclose the full residual using the exact binary endpoint and interval probabilities."""
    state_cost_factor = iv.exp(-1)
    errors = [
        abs(z[x] - state_cost_factor * sum(p * z[y] for y, p in edges))
        for x, edges in kernel.items()
    ]
    lower = max(v.a for v in errors) / (1 - state_cost_factor)
    upper = max(v.b for v in errors) / (1 - state_cost_factor)
    return iv.mpf([lower.a, upper.b])


def upper_float(bound):
    """Round outwards when displaying the upper end of a high-precision interval."""
    return math.nextafter(float(bound.b), math.inf)


def lower_float(bound):
    return math.nextafter(float(bound.a), -math.inf)


def assess(rows, optimal_cost, endpoint):
    kernel = probabilities(rows, iv.exp, iv.mpf)
    z = {x: iv.mpf(v) for x, v in endpoint.items()}
    error = error_enclosure(kernel, z)
    lower = {x: max(iv.mpf(0), (v - error.b).a) for x, v in z.items()}
    upper = {x: min(iv.mpf(1), (v + error.b).b) for x, v in z.items()}
    lower[TERMINAL] = upper[TERMINAL] = iv.mpf(1)
    if any(value <= 0 for value in lower.values()):
        raise ArithmeticError("The desirability lower bound must be positive for score comparisons.")

    decisions = {}
    for x, edges in rows.items():
        probabilities_x = dict(kernel[x])
        scores = {y: iv.mpf(cost) / 10 - iv.ln(z[y]) for y, _, cost in edges}
        chosen = min(scores, key=lambda y: scores[y].b)
        others = [y for y in scores if y != chosen]
        deltas = [-iv.ln(1 - error.b / z[y]) for y in scores if y != TERMINAL]
        delta = max((d.b for d in deltas), default=iv.mpf(0))
        margin = min(((scores[y] - scores[chosen]).a for y in others), default=iv.mpf("inf"))
        score_unique = margin > 2 * delta
        product_margin = min(
            ((probabilities_x[chosen] * lower[chosen] - probabilities_x[y] * upper[y]).a
             for y in others),
            default=iv.mpf("inf"),
        )
        product_unique = product_margin > 0
        phi = {y: cost + optimal_cost[y] for y, _, cost in edges}
        best = min(phi.values())
        positive_gaps = [v - best for v in phi.values() if v > best]
        gap = iv.mpf(min(positive_gaps)) / 10 if positive_gaps else iv.mpf("inf")
        top = max((-iv.ln(lower[y]) - iv.mpf(optimal_cost[y]) / 10).b for y in scores)
        bottom = min((-iv.ln(upper[y]) - iv.mpf(optimal_cost[y]) / 10).a for y in scores)
        spread = (top - bottom).b
        chosen_action = next(action for y, action, _ in edges if y == chosen)
        finite_optimal = margin >= 0 and gap.a > (spread + 2 * delta).b
        mode_optimal = (score_unique or product_unique) and gap.a > spread
        if (finite_optimal or mode_optimal) and phi[chosen] != best:
            raise ArithmeticError("A certified flip has positive original cost loss.")
        decisions[x] = {
            "successor": chosen,
            "action": chosen_action,
            "score_unique": score_unique,
            "product_unique": product_unique,
            "finite_gap_optimal": finite_optimal,
            "mode_gap_optimal": mode_optimal,
            "original_gap": min(positive_gaps) / 10 if positive_gaps else None,
            "product_margin_lower": lower_float(product_margin) if others else None,
            "first_flip_loss": (phi[chosen] - best) / 10,
            "score_margin_lower": lower_float(margin) if others else None,
            "twice_score_error_upper": upper_float(2 * delta),
            "mismatch_range_upper": upper_float(spread),
        }
    return error, decisions


def check_paths(net, decisions):
    for start in decisions:
        visited = set()
        state = start
        while state not in net.target:
            if state in visited:
                raise ArithmeticError("Modal feedback entered a cycle before reaching the target.")
            visited.add(state)
            row = decisions[state]
            _, mask, _ = net.actions[row["action"]]
            state = net.update[state ^ mask]
            successor = TERMINAL if state in net.target else state
            if successor != row["successor"]:
                raise ArithmeticError("The selected flip did not realize the selected successor.")


def run(history=None):
    mp.dps = iv.dps = 60
    totals = dict.fromkeys(("decisions", "score_unique", "product_unique", "finite_gap_optimal",
                            "mode_gap_optimal", "direct_optimal", "budget_decisions",
                            "proper_starts", "residual_checks", "tolerance_stops"), 0)
    summaries = []
    if history is not None:
        history.writerow(("model", "seed", "updates", "scaled_residual"))
    for name in MODELS:
        net = network(name)
        raw = raw_rows(net)
        optimum = direct_values(raw)
        rows = {x: sorted(edges, key=lambda edge: (edge[0] == TERMINAL, edge[0]))
                for x, edges in compress(raw).items() if x != TERMINAL}
        kernel = probabilities(rows, math.exp, float)
        reference = solve_desirability(rows)
        for seed in SEEDS:
            z, visits, checks, stop = simulate(kernel, seed)
            error, decisions = assess(rows, optimum, z)
            check_paths(net, decisions)
            if history is not None:
                history.writerows((name, seed, step, residual) for step, residual in checks)
            for key in ("score_unique", "product_unique", "finite_gap_optimal", "mode_gap_optimal"):
                totals[key] += sum(row[key] for row in decisions.values())
            totals["direct_optimal"] += sum(row["first_flip_loss"] == 0 for row in decisions.values())
            totals["decisions"] += len(decisions)
            totals["proper_starts"] += len(decisions)
            totals["budget_decisions"] += len(decisions) if stop == "budget" else 0
            totals["residual_checks"] += len(checks)
            totals["tolerance_stops"] += stop == "tolerance"
            encode = lambda state: format(state, f"0{net.n}b")
            summaries.append({
                "model": name, "seed": seed, "stop": stop, "updates": checks[-1][0],
                "minimum_visits": min(visits.values()), "residual_checks": len(checks),
                "scaled_residual_interval": [lower_float(error), upper_float(error)],
                "maximum_desirability_error": float(max(abs(z[x] - v) for x, v in reference.items())),
                "endpoint": {encode(x): z[x] for x in rows},
                "decisions": {
                    encode(x): {**row,
                                "successor": "target" if row["successor"] == TERMINAL else encode(row["successor"]),
                                "action": list(net.actions[row["action"]][0])}
                    for x, row in decisions.items()
                },
            })
    expected = dict(decisions=50, score_unique=50, product_unique=50, finite_gap_optimal=35,
                    mode_gap_optimal=38, direct_optimal=45, budget_decisions=21, proper_starts=50,
                    residual_checks=4536, tolerance_stops=7)
    if totals != expected:
        raise ArithmeticError(f"Sampling results differ from expected totals: {totals}")
    return {"totals": totals, "runs": summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", help="Write every scheduled residual check to this CSV file.")
    args = parser.parse_args()
    if args.history:
        with open(args.history, "w", encoding="utf-8", newline="") as stream:
            result = run(csv.writer(stream))
    else:
        result = run()
    print(json.dumps(result, indent=2, allow_nan=False))
