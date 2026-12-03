"""Evaluate the weighted first-exit T-LGL network with one or two state flips.
The 16 Boolean polynomials follow Murrugarra, Veliz-Cuba, Aguilar and Laubenbacher
(2016), https://doi.org/10.1186/s12918-016-0332-x (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Each coordinate is represented
as a product of factors over GF(2). Within a factor, add its monomials modulo
two. Each monomial lists its input nodes; the empty monomial denotes one.
"""

from array import array
from collections import Counter, deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import chain, combinations
from math import inf
from sys import getsizeof
from time import perf_counter_ns
from typing import Callable, Iterable

NODES = 16
N = 1 << NODES
TARGET = 1
ELIGIBLE = tuple(range(1, 16))
BIT10 = 1 << 6
ACTION_BITS = 8
ACTION_LIMIT = 1 << ACTION_BITS
ACTION_INDEX_MASK = ACTION_LIMIT - 1
STARTS = (6702, 14894)
POLYNOMIALS = (
    [[[2]], [[], [16]]],  # CREB
    [[[5], []], [[3], []], [[], [16]]],  # IFNG
    [[[2, 3], [2], [3]], [[], [16]]],  # P2
    [[[15]], [[], [16]]],  # GPCR
    [[[4]], [[], [16]]],  # SMAD
    [[[7], []], [[], [16]]],  # Fas
    [[[15]], [[], [16]]],  # sFas
    [[[15], []], [[6]], [[], [16]]],  # Ceramide
    [[[6, 8, 11], [6, 8], [6, 11], [6], [8]], [[], [16]]],  # DISC
    [[[9, 12, 13], [9, 12], [12, 13], [9], [12]], [[], [16]]],  # Caspase
    [[[9], []], [[], [16]]],  # FLIP
    [[[14], []], [[], [16]]],  # BID
    [[[12], []], [[], [16]]],  # IAP
    [[[9], []], [[], [16]]],  # MCL1
    [[[8], []], [[], [16]]],  # S1P
    [[[10, 16], [16], [10]]],  # Apoptosis
)



def _compile_polynomials():
    # Replace the variables in each monomial by their packed bit mask.
    return tuple(tuple(tuple(sum(1 << (NODES - i) for i in monomial)
                             for monomial in factor) for factor in coordinate)
                 for coordinate in POLYNOMIALS)

_POLYNOMIALS = _compile_polynomials()


def _validate_state(state):
    if type(state) is not int or not 0 <= state < N:
        raise ValueError("State ID must be an integer in 0,...,65535.")


def stp_index(state):
    """Convert a packed state ID to its one-based STP index."""
    _validate_state(state)
    return N - state


def from_stp_index(index):
    """Convert a one-based STP index to its packed state ID."""
    if type(index) is not int or not 1 <= index <= N:
        raise ValueError("STP index must be an integer in 1,...,65536.")
    return N - index


def update(state):
    """Apply the network map synchronously, with sums modulo two."""
    _validate_state(state)
    successor = 0
    for polynomial in _POLYNOMIALS:
        coordinate = 1
        for factor in polynomial:
            parity = 0
            for mask in factor:
                # A monomial is 1 iff every variable appearing in it is 1.
                # For the constant monomial (mask = 0) this test is always true.
                parity ^= int((state & mask) == mask)
            coordinate &= parity
        successor = (successor << 1) | coordinate
    return successor


def actions(budget):
    """Enumerate allowed tuples by cardinality, then lexicographic node order."""
    check_budget(budget)
    return tuple(nodes for size in range(budget + 1) for nodes in combinations(ELIGIBLE, size))


def flip_mask(nodes):
    """Encode distinct eligible nodes in any order. The marker is ineligible."""
    mask = 0
    for node in nodes:
        if type(node) is not int or node not in ELIGIBLE:
            raise ValueError("Eligible node indices are integers from 1 through 15.")
        bit = 1 << (NODES - node)
        if mask & bit:
            raise ValueError("A flip set must have distinct node indices.")
        mask |= bit
    return mask


def _admissible_mask(nodes, budget):
    check_budget(budget)
    mask = flip_mask(nodes)
    if mask.bit_count() > budget:
        raise ValueError("The intervention exceeds the specified flip budget.")
    return mask


def first_exit_step(state, nodes, budget):
    """Return terminalized successor and cost, using the singleton target's ID.

    The admissible input is validated even at the target. At the target it is
    ignored, and the virtual absorbing self-loop costs zero. Otherwise the
    step costs 1 + number of flips, including the step that enters the target.
    """
    _validate_state(state)
    mask = _admissible_mask(nodes, budget)
    if state == TARGET:
        return TARGET, 0
    cost = 1 + mask.bit_count()
    return update(state ^ mask), cost


def check_budget(budget):
    if budget not in (1, 2):
        raise ValueError("Choose flip budget 1 or 2.")


@dataclass
class Benchmark:
    table: array
    rows: dict

    def action_rows(self, budget):
        return self.rows[budget]


def load_benchmark():
    table = array("H", (update(s) for s in range(N)))
    rows = {r: tuple((flip_mask(a), 1 + len(a)) for a in actions(r)) for r in (1, 2)}
    return Benchmark(table, rows)


def _group_counts(off, on):
    return {"all_pretarget": off + on, "marker_off": off, "marker_on_pretarget": on}


def build_reverse(table, actions, target, compressed):
    """Construct the predecessor rows directly, looking up each candidate once.

    Actions are in increasing stage cost, cardinality, then lexicographic
    node order. The first action entering a successor class is consequently
    its canonical representative. The check below verifies that order.
    """
    state_count = len(table)
    if len(actions) > ACTION_LIMIT:
        raise ValueError("Too many physical actions for the edge encoding.")
    itemsize = array("I").itemsize
    largest_edge_word = ((state_count - 1) << ACTION_BITS) | ACTION_INDEX_MASK
    if largest_edge_word >= 1 << (8 * itemsize):
        raise ValueError("Unsigned array elements cannot encode the packed edge.")
    ranks = []
    for mask, cost in actions:
        nodes = tuple(i for i in range(1, 17) if mask & (1 << (16 - i)))
        ranks.append((cost, len(nodes), nodes))
    if ranks != sorted(ranks) or len({mask for mask, _ in actions}) != len(actions):
        raise ValueError("Expected distinct actions in cost and node order.")

    reverse = [array("I") for _ in range(state_count)]
    rows_by_group = [0, 0]
    edges_by_group = [0, 0]
    for source in range(state_count):
        if source == target:
            continue
        group = source & 1
        rows_by_group[group] += 1
        source_field = source << ACTION_BITS
        if compressed:
            first_action = {}
            for index, (mask, _) in enumerate(actions):
                successor = table[source ^ mask]
                first_action.setdefault(successor, index)
            for successor, index in first_action.items():
                reverse[successor].append(source_field | index)
            edges_by_group[group] += len(first_action)
        else:
            for index, (mask, _) in enumerate(actions):
                successor = table[source ^ mask]
                reverse[successor].append(source_field | index)
            edges_by_group[group] += len(actions)

    edges = _group_counts(*edges_by_group)
    candidates = _group_counts(*(rows * len(actions) for rows in rows_by_group))
    # Edge payload counts occupied array entries. It excludes allocation
    # slack, headers and the separately charged common model/action table.
    work = {
        "source_rows": _group_counts(*rows_by_group),
        "original_action_candidates": candidates,
        "truth_table_lookups": candidates["all_pretarget"],
        "model_equation_evaluations_after_table_initialization": 0,
        "successor_class_insert_or_find_calls": candidates["all_pretarget"] if compressed else 0,
        "stored_physical_edges": edges,
        "reverse_build_edge_inspections": edges,
        "edge_word_bytes": itemsize,
        "stored_edge_payload_bytes": {group: count * itemsize for group, count in edges.items()},
        "bookkeeping_edges": 0,
    }
    return reverse, work


def shortest_distances(reverse, costs, target):
    """Exhaust the finite basin, recording every inspected predecessor edge."""
    values = [inf] * len(reverse)
    values[target] = 0
    # Increasing STP index is decreasing packed state ID.
    queue = [(0, -target)]
    visits = 0
    marker_on_visits = 0
    improvements = 0
    stale = 0
    settled = 0
    while queue:
        distance, neg_successor = heappop(queue)
        successor = -neg_successor
        if values[successor] != distance:
            stale += 1
            continue
        settled += 1
        arcs = reverse[successor]
        visits += len(arcs)
        for arc in arcs:
            source = arc >> ACTION_BITS
            marker_on_visits += source & 1
            candidate = distance + costs[arc & ACTION_INDEX_MASK]
            if candidate < values[source]:
                values[source] = candidate
                heappush(queue, (candidate, -source))
                improvements += 1
    return values, {
        "predecessor_edge_inspections": _group_counts(visits - marker_on_visits, marker_on_visits),
        "relaxation_attempts": visits,
        "strict_improvements": improvements,
        "heap_pushes_including_initial_target": improvements + 1,
        "permanent_pops_including_target": settled,
        "stale_pops": stale,
    }


def recover(reverse, actions, values, target):
    """Select the first tight successor, then its minimum-cost physical flip.

    Visit finite successors in the prescribed priority order. For a single source
    and successor the incoming edges were appended in canonical action
    order. Only a tight edge can be selected, so a more expensive parallel
    action cannot displace a minimum-cost realizing flip.
    """
    policy = [None] * len(reverse)
    visits = 0
    marker_on_visits = 0
    tightness_checks = 0
    nonterminal = (s for s in reversed(range(len(reverse))) if s != target)
    for successor in chain(nonterminal, (target,)):
        continuation = values[successor]
        if continuation == inf:
            continue
        arcs = reverse[successor]
        visits += len(arcs)
        for arc in arcs:
            source = arc >> ACTION_BITS
            marker_on_visits += source & 1
            if policy[source] is None:
                mask, stage = actions[arc & ACTION_INDEX_MASK]
                tightness_checks += 1
                if stage + continuation == values[source]:
                    policy[source] = mask

    if any(policy[s] is None for s, value in enumerate(values) if s != target and value != inf):
        raise ArithmeticError("No realizing action for a finite pretarget state.")
    return policy, {
        "edge_inspections": _group_counts(visits - marker_on_visits, marker_on_visits),
        "exact_tightness_checks": tightness_checks,
        "finite_pretarget_actions_returned": sum(mask is not None for mask in policy),
    }


@dataclass(frozen=True)
class Work:
    basin_input_pairs: int
    basin_predecessor_visits: int
    finite_states: int
    bellman_sweeps: int
    bellman_input_evaluations: int
    confirmation_sweep_bound: int
    recovery_input_evaluations: int
    policy_edges_verified: int


@dataclass(frozen=True)
class Result:
    finite: tuple
    values: tuple
    policy: tuple
    successors: tuple
    stage_costs: tuple
    hitting_steps: tuple
    work: Work


def _target_boundary(target, actions_at):
    count = 0
    for _, successor, cost in actions_at(target):
        count += 1
        if (count > 1 or type(successor) is not int or successor != target
                or type(cost) is not int or cost != 0):
            raise ValueError("The target row must be empty or a single zero-cost self-loop.")


def _finite_basin(state_count, target, actions_at):
    """Reverse unweighted reachability on all physical actions, with no cost optimization."""
    word_type = "I" if state_count - 1 < 1 << (8 * array("I").itemsize) else "Q"
    predecessors = [array(word_type) for _ in range(state_count)]
    input_pairs = 0
    min_cost = None
    max_cost = 0
    for state in range(state_count):
        if state == target:
            continue
        seen = set()
        for label, successor, cost in actions_at(state):
            if label is None or label in seen:
                raise ValueError(f"State {state} needs distinct, non-None action labels.")
            seen.add(label)
            if type(successor) is not int or not 0 <= successor < state_count:
                raise ValueError(f"Invalid successor at state {state}.")
            if type(cost) is not int or cost <= 0:
                raise ValueError(f"Pretarget costs must be strictly positive integers at state {state}.")
            predecessors[successor].append(state)
            input_pairs += 1
            if min_cost is None or cost < min_cost:
                min_cost = cost
            if cost > max_cost:
                max_cost = cost

    finite = bytearray(state_count)
    finite[target] = 1
    queue = deque([target])
    reverse_visits = 0
    while queue:
        successor = queue.popleft()
        for state in predecessors[successor]:
            reverse_visits += 1
            if not finite[state]:
                finite[state] = 1
                queue.append(state)
    return tuple(bool(flag) for flag in finite), input_pairs, reverse_visits, min_cost, max_cost


def _recover_and_check(values, finite, target, actions_at):
    """Check every raw-action inequality; keep the first tight action in each finite row."""
    n = len(values)
    policy = [None] * n
    successors = [None] * n
    costs = [None] * n
    evaluations = 0
    for state in range(n):
        if state == target:
            continue
        best = inf
        for label, successor, cost in actions_at(state):
            evaluations += 1
            if finite[successor]:
                candidate = cost + values[successor]
                if values[state] > candidate:
                    raise ArithmeticError(f"Bellman inequality fails at state {state}, input {label}.")
                if candidate < best:
                    best = candidate
                    policy[state], successors[state], costs[state] = label, successor, cost
            # A move into the complement has infinite continuation. Its
            # inequality is automatic for finite and infinite source values.
        if best != values[state]:
            raise ArithmeticError(f"No action attains the Bellman value at state {state}.")
        if finite[state] and not values[successors[state]] < values[state]:
            raise ArithmeticError(f"Selected policy does not decrease value at state {state}.")
    return policy, successors, costs, evaluations


def _verify_arrival(values, finite, target, successors, costs):
    """Replay every selected path, sharing only previously verified suffixes."""
    n = len(values)
    steps = [None] * n
    steps[target] = 0
    verified_edges = 0
    for start in range(n):
        if not finite[start] or steps[start] is not None:
            continue
        state = start
        prefix = []
        while steps[state] is None:
            prefix.append(state)
            # The recovery check already established strict descent on this edge.
            state = successors[state]
        total = values[state]  # Previously verified cumulative cost to the target.
        for state in reversed(prefix):
            total += costs[state]
            steps[state] = 1 + steps[successors[state]]
            if total != values[state]:
                raise ArithmeticError(f"Original policy cost disagrees at state {state}.")
            verified_edges += 1
    return tuple(steps), verified_edges


def solve_fv(state_count, target, actions_at, boundaries):
    """Synchronous first-exit recursion of Fornasini and Valcher (2014), DOI 10.1109/TAC.2013.2294821."""
    if type(state_count) is not int or state_count < 1:
        raise ValueError("state_count must be a positive integer.")
    if type(target) is not int or not 0 <= target < state_count:
        raise ValueError("The target must be a valid state index.")
    _target_boundary(target, actions_at)
    finite, raw_pairs, reverse_visits, min_cost, max_cost = _finite_basin(state_count, target, actions_at)
    boundaries["solve"] = perf_counter_ns()
    active = tuple(state for state, flag in enumerate(finite) if flag and state != target)
    bound = 1 if not active else 1 + (len(active) * max_cost + min_cost - 1) // min_cost
    values = [0 if flag else inf for flag in finite]

    sweeps = 0
    evaluations = 0
    while True:
        next_values = values.copy()
        for state in active:
            best = inf
            for _, successor, cost in actions_at(state):
                evaluations += 1
                if finite[successor]:
                    candidate = cost + values[successor]
                    if candidate < best:
                        best = candidate
            if best == inf or best < values[state]:
                raise ArithmeticError(f"Inconsistent finite-basin update at state {state}.")
            next_values[state] = best
        sweeps += 1
        if next_values == values:
            break
        if sweeps >= bound:
            raise ArithmeticError("Synchronous recursion exceeded its certified step bound.")
        values = next_values

    boundaries["recover"] = perf_counter_ns()
    policy, successors, costs, recovery_count = _recover_and_check(values, finite, target, actions_at)
    if recovery_count != raw_pairs:
        raise ValueError("Action-row cardinality changed between basin discovery and recovery.")
    steps, verified_edges = _verify_arrival(values, finite, target, successors, costs)
    work = Work(raw_pairs, reverse_visits, len(active)+1, sweeps, evaluations, bound,
                recovery_count, verified_edges)
    return Result(finite, tuple(values), tuple(policy), tuple(successors), tuple(costs), steps, work)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def independent_actions(budget):
    require(type(budget) is int and budget in (1, 2), "Expected flip budget 1 or 2.")
    result = {}
    for size in range(budget + 1):
        for nodes in combinations(range(1, 16), size):
            # Direct bit-string construction is independent of the packed-mask calculation.
            digits = "".join("1" if i in nodes else "0" for i in range(1, 17))
            result[int(digits, 2)] = (1 + size, nodes)
    return result


def exact_cost(state):
    if state == TARGET:
        return 0
    if state & 1:
        return 1
    return 2 if state & BIT10 else 3


def replay_policy(method, table, actions, values, masks):
    # Independent replay from every physical start. Each path has at most three
    # positive-cost steps, so no shared suffix or policy-derived value is needed.
    hit_histogram = Counter()
    physical_steps = 0
    for start in range(N):
        state, total, steps = start, 0, 0
        while state != TARGET:
            mask = masks[state]
            if type(mask) is not int or mask not in actions:
                raise ValueError(f"{method} invalid physical input at {state}: {mask!r}.")
            successor = table[state ^ mask]
            charge = actions[mask][0]
            if values[state] != charge + values[successor]:
                raise ValueError(f"{method} selected a nontight physical input at {state}.")
            total += charge
            steps += 1
            if total > values[start]:
                raise ValueError(f"{method} failed to reach target at optimal cost from {start}.")
            state = successor
        require(total == values[start], f"{method} replay cost mismatch at {start}.")
        physical_steps += steps
        hit_histogram[steps] += 1
    return {"initial_states_replayed": N, "finite_pretarget_first_controls_verified": N - 1,
            "physical_transitions_replayed_including_suffixes": physical_steps,
            "first_hitting_time_histogram": {str(k): v for k, v in sorted(hit_histogram.items())}}


@dataclass(frozen=True)
class Problem:
    initial: int
    allowed_states: frozenset[int]
    controls_at: Callable[[int], Iterable[int]]
    transition: Callable[[int, int], int]
    stage_cost: Callable[[int, int], int]
    destinations: frozenset[int]
    terminal_cost: Callable[[int], int]

    def __post_init__(self):
        if any(type(s) is not int or s < 1 for s in self.allowed_states | self.destinations):
            raise ValueError("Physical states must have positive integer STP indices.")
        if self.initial not in self.allowed_states:
            raise ValueError("Initial state is outside the state constraint.")


def _physical_row(problem, state):
    """Original admissible controls with admissible successor states, before merging."""
    for control in sorted(problem.controls_at(state)):
        if type(control) is not int or control < 1:
            raise ValueError("Controls must have positive integer STP indices.")
        successor = problem.transition(state, control)
        if type(successor) is not int or successor < 1:
            raise ValueError("Invalid physical successor index.")
        if successor not in problem.allowed_states:
            continue
        cost = problem.stage_cost(state, control)
        if type(cost) is not int or cost < 0:
            raise ValueError("The reproduction requires nonnegative integer stage costs.")
        yield control, successor, cost


def replay(problem, states, controls):
    """Replay a specified physical trajectory with the original controls and costs."""
    states, controls = list(states), list(controls)
    if not states or states[0] != problem.initial or len(states) != len(controls) + 1:
        raise ValueError("Inconsistent initial state or path length.")
    if any(s not in problem.allowed_states for s in states):
        raise ValueError("Path visits a forbidden physical state.")
    costs = []
    for source, control, target in zip(states, controls, states[1:]):
        if control not in problem.controls_at(source):
            raise ValueError(f"Forbidden control {control} at state {source}.")
        if problem.transition(source, control) != target:
            raise ValueError(f"Control {control} does not realize {source} -> {target}.")
        costs.append(problem.stage_cost(source, control))
    if states[-1] not in problem.destinations:
        raise ValueError("The final state is outside the destination set.")
    terminal_cost = problem.terminal_cost(states[-1])
    return {
        "states": states, "controls": controls, "physical_steps": len(controls),
        "stage_costs": costs, "terminal_cost": terminal_cost,
        "total_cost": sum(costs) + terminal_cost,
    }


def build_problem(data, budget, start):
    """Leave the singleton target with only its zero-cost stopping arc."""
    action_rows = data.action_rows(budget)
    physical_actions = actions(budget)
    expected = tuple((flip_mask(nodes), 1 + len(nodes)) for nodes in physical_actions)
    if tuple(action_rows) != expected:
        raise ValueError("Solver inputs differ from the specified flip order or weights.")
    table = data.table
    target_stp = stp_index(TARGET)
    control_indices = range(1, 1 + len(physical_actions))

    def transition(state, control):
        mask, _ = action_rows[control - 1]
        successor = table[(N - state) ^ mask]
        return N - successor

    problem = Problem(
        initial=stp_index(start),
        allowed_states=frozenset(range(1, N + 1)),
        controls_at=lambda state: () if state == target_stp else control_indices,
        transition=transition,
        stage_cost=lambda state, control: action_rows[control - 1][1],
        destinations=frozenset([target_stp]),
        terminal_cost=lambda state: 0,
    )
    return problem


def _gao_graph(problem):
    """Reachable STG+ construction from Gao et al. (2022), DOI 10.1109/TNNLS.2020.3027599."""
    queue = deque([problem.initial])
    reached = {problem.initial}
    graph = {}
    raw_count = 0
    while queue:
        state = queue.popleft()
        row = {}
        for control, successor, cost in _physical_row(problem, state):
            raw_count += 1
            if successor not in row or cost < row[successor][0]:
                row[successor] = (cost, control)
            if successor not in reached:
                reached.add(successor)
                queue.append(successor)
        graph[state] = row
    terminal = {s: problem.terminal_cost(s) for s in sorted(reached & problem.destinations)}
    if any(type(h) is not int for h in terminal.values()):
        raise ValueError("An integer terminal cost is required.")
    shift = min([0, *terminal.values()])
    for state, cost in terminal.items():
        graph[state][0] = (cost - shift, None)
    return graph, raw_count, shift


def _forward_graph(problem):
    """Build every reachable pretarget row before querying the shortest path."""
    frontier = deque([problem.initial])
    discovered = {problem.initial}
    graph = {}
    raw_count = 0
    while frontier:
        state = frontier.popleft()
        row = {}
        for control, successor, cost in _physical_row(problem, state):
            raw_count += 1
            previous = row.get(successor)
            if previous is None or cost < previous[0]:
                row[successor] = (cost, control)
        for successor in row:
            if successor not in discovered:
                discovered.add(successor)
                frontier.append(successor)
        graph[state] = row
    # The first-exit objective uses the single zero-cost stopping edge.
    for state in problem.destinations.intersection(discovered):
        if problem.terminal_cost(state) != 0 or graph[state]:
            raise ValueError("The first-exit target must have only the stopping option.")
        graph[state][0] = (0, None)
    return graph, raw_count, 0


def _groups(off, on):
    return {"all_pretarget": off + on, "marker_off": off, "marker_on_pretarget": on}


def _graph_counts(graph, original_count, action_count, target):
    if graph.get(target) != {0: (0, None)}:
        raise ValueError("Missing zero-cost stopping edge.")
    rows = [0, 0]
    physical_edges = [0, 0]
    row_dict_bytes = [0, 0]
    for state, row in graph.items():
        if state == target:
            continue
        # N is even; ascending STP and descending packed IDs have the same parity.
        group = state & 1
        rows[group] += 1
        physical_edges[group] += len(row)
        row_dict_bytes[group] += getsizeof(row)
    raw = _groups(*(n * action_count for n in rows))
    if raw["all_pretarget"] != original_count:
        raise ValueError("Incomplete enumeration of physical inputs.")
    edges = _groups(*physical_edges)
    pair_bytes = getsizeof((0, None))
    # Each retained edge owns one (cost,control) pair, plus its mapping slot.
    # getsizeof(row) includes its slots. Integer objects, source/successor keys,
    # allocator overhead and transient construction storage are excluded.
    shallow_group = _groups(*(d + n * pair_bytes for d, n in zip(row_dict_bytes, physical_edges)))
    boundary_bytes = getsizeof(graph[target]) + pair_bytes
    return {
        "reachable_physical_states_including_target": len(graph),
        "source_rows": _groups(*rows),
        "original_action_candidates": raw,
        "physical_successor_table_lookups": original_count,
        "additional_autonomous_evaluations_after_table_construction": 0,
        "stored_physical_edges": edges,
        "represented_physical_edge_fields": {g: 3 * n for g, n in edges.items()},
        "physical_row_mapping_and_edge_tuple_shallow_bytes": shallow_group,
        "root_mapping_shallow_bytes": getsizeof(graph),
        "target_mapping_and_sink_edge_tuple_shallow_bytes": boundary_bytes,
        "graph_container_bytes_excluding_integers": (
            getsizeof(graph) + shallow_group["all_pretarget"] + boundary_bytes),
        "sink_vertices": 1, "stopping_edges": 1,
    }


def _search_counts(physical, sink, off_visits, improvements, sink_improvements,
                   stale, settled, remaining):
    return {
        "physical_edge_inspections": physical,
        "physical_edge_inspections_by_source": _groups(off_visits, physical - off_visits),
        "physical_relaxation_attempts": physical,
        "physical_strict_improvements": improvements - sink_improvements,
        "sink_edge_inspections": sink, "sink_relaxation_attempts": sink,
        "sink_strict_improvements": sink_improvements,
        "heap_pushes_including_initial": improvements + 1, "stale_pops": stale,
        "settled_physical": settled, "settled_sink": 1, "remaining_heap_entries": remaining,
    }


def _gao_search(graph, start, target):
    """Strict Dijkstra relaxation on STG+ with physical-before-sink keys."""
    distance = {start: 0}
    predecessor = {}
    heap = [(0, False, start)]
    improvements = stale = settled = 0
    physical = sink = sink_improvements = off_visits = 0
    while heap:
        value, _, state = heappop(heap)
        if value != distance[state]:
            stale += 1
            continue
        if state == 0:
            break
        settled += 1
        row = graph[state]
        if state == target:
            sink += len(row)
        else:
            physical += len(row)
            if state % 2 == 0:
                off_visits += len(row)
        for successor, (weight, control) in row.items():
            candidate = value + weight
            if candidate < distance.get(successor, inf):
                improvements += 1
                sink_improvements += int(successor == 0)
                distance[successor] = candidate
                predecessor[successor] = (state, control)
                heappush(heap, (candidate, successor == 0, successor))
    else:
        raise ValueError("No physical path to the benchmark destination.")
    return distance[0], predecessor, _search_counts(physical, sink, off_visits, improvements,
                                                    sink_improvements, stale, settled, len(heap))


def _forward_search(graph, start, target):
    frontier = [(0, False, start)]
    best = {start: 0}
    parent = {}
    physical = boundary = off_visits = improved = improved_boundary = stale = settled = 0
    while frontier:
        cost, is_sink, source = heappop(frontier)
        if best[source] != cost:
            stale += 1
            continue
        if is_sink:
            return cost, parent, _search_counts(physical, boundary, off_visits, improved,
                                                improved_boundary, stale, settled, len(frontier))
        settled += 1
        row = graph[source]
        if source == target:
            boundary += len(row)
        else:
            physical += len(row)
            if source % 2 == 0:
                off_visits += len(row)
        for successor, (step, control) in row.items():
            proposed = cost + step
            if proposed >= best.get(successor, inf):
                continue
            improved += 1
            improved_boundary += int(successor == 0)
            best[successor] = proposed
            parent[successor] = source, control
            heappush(frontier, (proposed, successor == 0, successor))
    raise ValueError("Search exhausted the reachable graph before reaching its sink.")


def _recover(start, target, parent):
    if parent[0] != (target, None):
        raise ValueError("The sink predecessor must be the true target.")
    reverse_states, reverse_controls = [target], []
    while reverse_states[-1] != start:
        previous, control = parent[reverse_states[-1]]
        reverse_controls.append(control)
        reverse_states.append(previous)
    return list(reversed(reverse_states)), list(reversed(reverse_controls))


def run_query(data, method, budget, start):
    """Return the physical answer, phase durations in ns, and deterministic counts."""
    t0 = perf_counter_ns()
    if method not in {"gao", "forward"}:
        raise ValueError(f"Unexpected point-query method {method!r}.")
    problem = build_problem(data, budget, start)
    target = stp_index(TARGET)
    action_sets = actions(budget)
    build = _gao_graph if method == "gao" else _forward_graph
    graph, raw, shift = build(problem)
    construction = _graph_counts(graph, raw, len(action_sets), target)
    t1 = perf_counter_ns()
    search = _gao_search if method == "gao" else _forward_search
    value, parent, search_work = search(graph, problem.initial, target)
    value += shift
    t2 = perf_counter_ns()
    state_labels, controls = _recover(problem.initial, target, parent)
    states = [from_stp_index(index) for index in state_labels]
    flips = [action_sets[label - 1] for label in controls]
    masks = [flip_mask(nodes) for nodes in flips]
    t3 = perf_counter_ns()
    path = replay(problem, state_labels, controls)
    if (target in state_labels[:-1] or path["terminal_cost"] != 0
            or path["total_cost"] != value or states[0] != start):
        raise ValueError("Mismatch in first-hit path, terminal cost or total cost.")
    for current, nodes, dest, cost in zip(states, flips, states[1:], path["stage_costs"]):
        if first_exit_step(current, nodes, budget) != (dest, cost):
            raise ValueError("Recovered control fails the uncached polynomial first-exit replay.")
    output = {"value": value, "states": states, "masks": masks, "stage_costs": path["stage_costs"]}
    counts = {
        "construction": construction, "search": search_work,
        "recovery": {"physical_edges_backtracked": len(controls), "sink_edges_backtracked": 1},
        "verification": {"physical_edges_replayed": len(controls),
                         "physical_successor_table_lookups": len(controls),
                         "uncached_autonomous_polynomial_evaluations": len(controls)},
    }
    t4 = perf_counter_ns()
    return output, {"build": t1-t0, "solve": t2-t1, "recover": t3-t2, "verify": t4-t3}, counts


def run_all(data, method, budget):
    begin = perf_counter_ns()
    action_rows = data.action_rows(budget)
    if method == 'FV':
        def physical_row(state):
            if state != TARGET:
                for mask, cost in action_rows:
                    yield mask, data.table[state ^ mask], cost
        boundaries = {}
        result = solve_fv(N, TARGET, physical_row, boundaries)
        values, masks = result.values, result.policy
        build_end, solve_end = boundaries["solve"], boundaries["recover"]
        if result.work.bellman_sweeps != 4:
            raise ArithmeticError("Expected a confirming fourth synchronous sweep.")
        counts = {"sweeps": result.work.bellman_sweeps}
    else:
        reverse, _ = build_reverse(data.table, action_rows, TARGET, method == 'C-SP')
        build_end = perf_counter_ns()
        values, search = shortest_distances(reverse, tuple(w for _, w in action_rows), TARGET)
        solve_end = perf_counter_ns()
        masks, _ = recover(reverse, action_rows, values, TARGET)
        del reverse
        counts = {"edges": search["predecessor_edge_inspections"],
                  "word_bytes": array("I").itemsize}
        expected = {('U-SP',1): (1048560,524288), ('C-SP',1): (432127,399360),
                    ('U-SP',2): (7929735,3964928), ('C-SP',2): (2321151,2288384)}
        if expected[method,budget] != (counts["edges"]["all_pretarget"], counts["edges"]["marker_off"]):
            raise ArithmeticError("Unexpected predecessor counts.")
    before_replay = perf_counter_ns()
    replayed = replay_policy(method, data.table, independent_actions(budget), values, masks)
    finish = perf_counter_ns()
    if any(value != exact_cost(i) for i, value in enumerate(values)):
        raise ArithmeticError("Cost array disagrees with the independent statewise values.")
    counts["valued_states"] = len(values)
    counts["physical_first_hitting_times"] = replayed["first_hitting_time_histogram"]
    counts["value_histogram"] = dict(Counter(values))
    return counts, {"build":build_end-begin, "solve":solve_end-build_end,
                    "recover":before_replay-solve_end, "verify":finish-before_replay}, finish


def autonomous_basins(data):
    table = data.table
    fixed = {s for s, successor in enumerate(table) if successor == s}
    if fixed != {TARGET, *STARTS}:
        raise ArithmeticError("Unexpected autonomous fixed points.")
    attractor = {s:s for s in fixed}
    steps = {s:0 for s in fixed}
    for start in range(N):
        state = start
        path = []
        seen = set()
        while state not in attractor:
            if state in seen:
                raise ArithmeticError("Unexpected autonomous cycle.")
            seen.add(state)
            path.append(state)
            state = table[state]
        for visited in reversed(path):
            attractor[visited] = attractor[state]
            steps[visited] = steps[state] + 1
            state = visited
    layers = {stp_index(attractor_id): Counter() for attractor_id in fixed}
    for start in range(N):
        layers[stp_index(attractor[start])][steps[start]] += 1
    if [layers[58834][i] for i in range(4)] != [1, 11, 24, 24]:
        raise ArithmeticError("Unexpected distance layers in the small disease basin.")
    initial = STARTS[0]
    between = table[initial ^ BIT10]
    masks = data.action_rows(2)
    first_row = Counter(table[initial ^ mask] for mask, _ in masks)
    second_row = Counter(table[between ^ mask] for mask, _ in masks)
    if (stp_index(between) != 58833 or len(first_row) != 68 or
            first_row[between] != 5 or second_row != {TARGET:121} or table[between] != TARGET):
        raise ArithmeticError("The two-update intervention failed the physical row check.")
    return {"unforced_first_arrivals_by_time":layers,
            "unforced_basin_sizes_by_stp_index":
            {stp_index(attractor):size for attractor,size in Counter(attractor.values()).items()},
            "two_update_path_stp":[stp_index(s) for s in (initial, between, TARGET)],
            "first_row_distinct_successors":len(first_row), "second_row_distinct_successors":len(second_row),
            "first_row_actions_to_intermediate":first_row[between], "second_row_actions_to_target":second_row[TARGET]}
