"""Minimum-time control of the nine-variable arabinose operon.

Model and one-based state/input convention: Gao et al., IEEE TNNLS (2022),
doi:10.1109/TNNLS.2020.3027599. Discounted policy iteration with an inactive
chance constraint: Guo et al., doi:10.1109/TAC.2026.3710116.
"""

from collections import deque
from fractions import Fraction
import json


def bits(label, width):
    """Decode a one-based STP label, with the most significant bit first."""
    word = (1 << width) - label
    return tuple((word >> bit) & 1 for bit in reversed(range(width)))


def successor(state, control):
    """Evaluate one synchronous update on the physical network."""
    a, am, ara_plus, c, _, d, ms, mt, t = bits(state, 9)
    ae, aem, ara_minus, ge = bits(control, 4)
    updated = (
        ae and t,
        (aem and t) or ae,
        (am or a) and ara_minus,
        not ge,
        ms,
        (not ara_plus) and ara_minus,
        ara_plus and c and not d,
        ara_plus and c,
        mt,
    )
    word = 0
    for bit in updated:
        word = (word << 1) | bit
    return 512 - word


def policy_values(transitions, policy, target, discount):
    """Evaluate the policy with absorbing boundary and unit reward at the target."""
    values = [Fraction(0)] * len(transitions)
    values[target] = 1 / (1 - discount)
    # Index zero is unused; the physical state and control labels start at one.
    for _ in range(len(transitions)):
        updated = values.copy()
        for state in range(1, len(transitions)):
            if state != target:
                updated[state] = discount * values[transitions[state][policy[state] - 1]]
        if updated == values:
            return values
        values = updated
    raise ArithmeticError("Fixed-policy evaluation exceeded the number of states.")


def policy_iteration(transitions, target, discount):
    """Improve from input 1 at every state. Pick the smallest optimal input at ties."""
    policy = [1] * len(transitions)
    iterations = 0
    while True:
        values = policy_values(transitions, policy, target, discount)
        improved = policy.copy()
        for state in range(1, len(transitions)):
            if state != target:
                scores = [values[end] for end in transitions[state]]
                improved[state] = scores.index(max(scores)) + 1
        iterations += 1
        if improved == policy:
            return values, policy, iterations
        policy = improved


def minimum_times(transitions, target):
    """Find the first-entry time from every state by reverse breadth-first search."""
    predecessors = [[] for _ in transitions]
    for state, row in enumerate(transitions[1:], 1):
        for end in set(row):
            predecessors[end].append(state)
    times = [None] * len(transitions)
    times[target] = 0
    queue = deque([target])
    while queue:
        end = queue.popleft()
        for state in predecessors[end]:
            if times[state] is None:
                times[state] = 1 + times[end]
                queue.append(state)
    return times


def run():
    start, target = 9, 410
    discount = Fraction(9, 10)
    physical_rows = [()] + [
        tuple(successor(state, action) for action in range(1, 17))
        for state in range(1, 513)
    ]
    values, policy, iterations = policy_iteration(physical_rows, target, discount)
    times = minimum_times(physical_rows, target)
    for state, row in enumerate(physical_rows[1:], 1):
        time = times[state]
        if time is None or values[state] != discount**time / (1 - discount):
            raise ArithmeticError(f"Value and minimum time disagree at state {state}.")
        if state == target:
            continue
        best_value = max(values[end] for end in row)
        for end in row:
            if (values[end] == best_value) != (times[end] == time - 1):
                raise ArithmeticError(f"Optimal input sets disagree at state {state}.")
    if times[start] != 3 or values[start] != Fraction(729, 100):
        raise ArithmeticError("The minimum-time benchmark differs at state 9.")
    path, actions = [start], []
    for _ in range(times[start]):
        action = policy[path[-1]]
        actions.append(action)
        path.append(successor(path[-1], action))
    if path[-1] != target:
        raise ArithmeticError("The selected inputs did not reach the target in minimum time.")
    return {
        "states": 512,
        "inputs": 16,
        "discount": str(discount),
        "policy_evaluations": iterations,
        "minimum_updates": times[start],
        "start_value": str(values[start]),
        "terminal_value": str(values[target]),
        "state_sequence": path,
        "input_sequence": actions,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
