"""Enumerate pre-update flips and check the resulting first-exit policies.

The modified three-node fixed point changes one update of Liu et al.,
doi:10.1109/TNNLS.2021.3106918. The cyclin-mutant dynamics follow Orlando et al.,
doi:10.1038/nature06955, supplementary table 6a.
"""
import argparse
import csv
import heapq
import itertools
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from mpmath import iv


TERMINAL = -1
GRID = (2, 4, 6, 8, 10, 12, 15, 20)  # Integer tenths of one cost unit.
SMALL = ('modified_fixed_point', 'zero_sink', 'alternating_target', 'absorbing_bit')
GENES = ('MBF', 'SBF', 'YOX1', 'HCM1', 'YHP1', 'SFF', 'ACE2', 'SWI5', 'CLN3')


@dataclass
class Network:
    n: int
    target: frozenset
    update: tuple
    actions: tuple


def network(name, weights=(4, 10), budget=1):
    """Store physical next states as integers; node 1 occupies the most significant bit."""
    if name == 'cyclin_mutant':
        n, targets = 9, (0,)
        node_costs = (10,) * n

        def update(s):
            mbf, sbf, yox1, hcm1, yhp1, sff, ace2, swi5, cln3 = s
            eta = 1 - (yox1 & yhp1)
            return (cln3, (cln3 | mbf) & eta, mbf & sbf, mbf & sbf, mbf | sbf,
                    sbf & hcm1, sff, sff, swi5 & ace2 & eta)
    else:
        rules = {
            'modified_fixed_point': (3, (6,), lambda s: s if s == (1,1,0) else (1-s[1], s[0] & (1-s[2]), s[1])),
            'zero_sink': (3, (0,), lambda s: (0, s[2], 0)),
            'alternating_target': (3, (4,6), lambda s: (s[0], 1-s[1], s[0] & s[2])),
            'absorbing_bit': (3, (1,), lambda s: (0, s[0], s[0] | s[2])),
            'and_gate': (2, (0,), lambda s: (s[0] & s[1], 0)),
            'shift_or': (3, (1,), lambda s: (0, s[0], s[1] | s[2])),
        }
        n, targets, update = rules[name]
        node_costs = (0, 0) if name in SMALL else weights
        budget = 2
    next_states = tuple(int(''.join(map(str, update(bits))), 2)
                        for bits in itertools.product((0, 1), repeat=n))
    # Families are ordered by cardinality, then by increasing node tuple.
    actions = [nodes for k in range(budget+1)
               for nodes in itertools.combinations(range(1, len(node_costs)+1), k)]
    return Network(n, frozenset(targets), next_states, tuple(
        (nodes, sum(1 << (n-i) for i in nodes), sum(node_costs[i-1] for i in nodes))
        for nodes in actions))


def raw_rows(net):
    rows = {}
    for x in range(2**net.n):
        if x in net.target:
            continue
        edges = []
        for a, (_, mask, cost) in enumerate(net.actions):
            physical = net.update[x ^ mask]
            edges.append((TERMINAL if physical in net.target else physical, a, cost))
        rows[x] = edges
    return rows


def compress(raw):
    rows = {}
    for x, edges in raw.items():
        best = {}
        for y, a, cost in edges:
            if y not in best or (cost, a) < best[y]:
                best[y] = (cost, a)
        rows[x] = [(y, best[y][1], best[y][0]) for y in sorted(best, reverse=True)]
    return rows


def direct_values(rows):
    reverse = defaultdict(list)
    for x, edges in rows.items():
        for y, _, cost in edges:
            reverse[y].append((x, 10 + cost))
    dist = {TERMINAL: 0}
    heap = [(0, TERMINAL)]
    while heap:
        value, y = heapq.heappop(heap)
        if value != dist[y]:
            continue
        for x, cost in reverse[y]:
            candidate = value + cost
            if candidate < dist.get(x, math.inf):
                dist[x] = candidate
                heapq.heappush(heap, (candidate, x))
    return dist


def horizon_values(rows):
    """Finite-horizon relaxation with a terminal penalty above every simple path cost."""
    horizon = len(rows)
    penalty = (horizon+1)*max(10+c for row in rows.values() for _, _, c in row)
    v = {x: penalty for x in rows}
    v[TERMINAL] = 0
    first_fixed = None
    layers = []
    for step in range(1, horizon+1):
        next_v = {x: min(10+c+v[y] for y, _, c in row) for x, row in rows.items()}
        next_v[TERMINAL] = 0
        if first_fixed is None:
            policy = {x: choose(row, lambda e: e[2]+v[e[0]]) for x,row in rows.items()}
            layers.append(policy)
            if next_v == v:
                first_fixed = step
        v = next_v
    return v, first_fixed, layers


def kernel(rows, epsilon=0.0):
    probabilities = {}
    for x, row in rows.items():
        weights = [math.exp(-c/10) for _, _, c in row]
        total = math.fsum(weights)
        probabilities[x] = [(y, (1-epsilon)*w/total+epsilon/len(row))
                            for (y, _, _), w in zip(row, weights)]
    return probabilities


def desirability(probabilities):
    beta = math.exp(-1)
    z = {x: 1.0 for x in probabilities}
    z[TERMINAL] = 1.0
    for _ in range(10000):
        updated = {x: beta*math.fsum(p*z[y] for y,p in row)
                   for x,row in probabilities.items()}
        updated[TERMINAL] = 1.0
        if max(abs(z[x]-updated[x]) for x in z)/(1-beta) < 1e-14:
            return updated
        z = updated
    raise ArithmeticError('Desirability iteration did not reach its tolerance')


def score_intervals(rows, z):
    """Bound all unsmoothed scores using the outward-rounded full residual."""
    beta = iv.exp(-1)
    weights = {c: iv.exp(-iv.mpf(c)/10) for row in rows.values() for _,_,c in row}
    zi = {x: iv.mpf(v) for x,v in z.items()}
    residual = iv.mpf(0)
    for x,row in rows.items():
        denom = sum(weights[c] for _,_,c in row)
        numerator = sum(weights[c]*zi[y] for y,_,c in row)
        r = abs(zi[x]-beta*numerator/denom)
        if r.b > residual.b:
            residual = r.b
    radius = (residual/(1-beta)).b
    costs = {x: -iv.ln(v+iv.mpf([-1,1])*radius) for x,v in zi.items() if x != TERMINAL}
    costs[TERMINAL] = iv.mpf(0)
    return {x: {y: iv.mpf(c)/10+costs[y] for y,_,c in row} for x,row in rows.items()}


def choose(row, score):
    return min(row, key=lambda e: (score(e), -e[0], e[1]))


def rollout(net, policy, x, *, horizon=None):
    steps = []
    seen = set()
    while x not in net.target:
        if x in seen:
            raise ValueError('Nonterminal cycle in feedback')
        seen.add(x)
        if horizon is None:
            y, a, cost = policy[x]
        else:
            remaining = horizon-len(steps)
            if remaining <= 0:
                raise ValueError('Feedback exhausted its finite horizon')
            y, a, cost = policy[min(remaining, len(policy))-1][x]
        _, mask, physical_cost = net.actions[a]
        actual = net.update[x ^ mask]
        if (TERMINAL if actual in net.target else actual) != y or physical_cost != cost:
            raise ValueError('Inconsistent physical flip')
        steps.append((x,a,cost))
        x = actual
    return steps


def cycle_of(net, start):
    sequence = []
    x = start
    while x not in sequence:
        sequence.append(x)
        x = net.update[x]
    return tuple(sequence[sequence.index(x):])


def phenotype(net, mode, paths):
    cohort = [x for x in range(2**net.n) if set(cycle_of(net, x)).isdisjoint(net.target)]
    cycle = cycle_of(net, cohort[0])
    assert all(set(cycle_of(net,x)) == set(cycle) for x in cohort)
    horizon = max(map(len, paths.values()))
    activity = {}
    for condition in ['uncontrolled','feedback']:
        states = cohort[:]
        fractions = []
        for t in range(horizon+1):
            fractions.append([sum((x >> (net.n-i-1)) & 1 for x in states)/len(states)
                              for i in range(net.n)])
            if t < horizon:
                states = [net.update[x ^ (net.actions[mode[x][1]][1] if
                          condition == 'feedback' and x not in net.target else 0)] for x in states]
        activity[condition] = fractions
    times, flips, joint = Counter(), Counter(), Counter()
    interventions = [[0]*(net.n+1) for _ in range(horizon)]
    for path in paths.values():
        nonempty = sum(bool(net.actions[a][0]) for _,a,_ in path)
        times[len(path)] += 1
        flips[nonempty] += 1
        joint[len(path), nonempty] += 1
        for t in range(horizon):
            nodes = net.actions[path[t][1]][0] if t < len(path) else ()
            interventions[t][nodes[0] if nodes else 0] += 1
    return {'uncontrolled_target_basin': 2**net.n-len(cohort), 'competing_basin':len(cohort),
            'cycle_stp_indices': [2**net.n-x for x in cycle], 'gene_order':GENES, 'cohort_activity':activity,
            'entry_time_counts':dict(times), 'intervention_counts':dict(flips),
            'entry_time_by_interventions': [[t,k,n] for (t,k),n in sorted(joint.items())],
            'interventions_by_time_empty_then_nodes':interventions}


def study(name, weights=(4, 10), budget=1):
    net = network(name, weights, budget)
    assert all(net.update[x] in net.target for x in net.target)
    raw = raw_rows(net)
    rows = compress(raw)
    original = direct_values(raw)
    if not all(x in original for x in rows):
        raise ValueError('This study requires target reachability from each initial state')
    # Compare the cardinality-first representative with a cost-then-lexicographic choice.
    representative_differences = 0
    for x, row in rows.items():
        alternative = {}
        for y, a, cost in raw[x]:
            key = (cost, net.actions[a][0])
            if y not in alternative or key < alternative[y]:
                alternative[y] = key
        representative_differences += sum(alternative[y] != (c, net.actions[a][0]) for y,a,c in row)
    dynamic, fixed, layers = horizon_values(rows)
    assert direct_values(rows) == original == dynamic
    z = desirability(kernel(rows))
    score = {x:-math.log(v) for x,v in z.items()}
    band = score_intervals(rows, z)
    mode = {x:choose(row, lambda e: e[2]/10+score[e[0]]) for x,row in rows.items()}
    for graph in (raw, rows):
        optimal = {x:choose(row, lambda e:e[2]+original[e[0]]) for x,row in graph.items()}
        for x in graph:
            assert sum(10+c for _,_,c in rollout(net, optimal, x)) == original[x]
    for x in rows:
        path = rollout(net, layers, x, horizon=len(rows))
        assert sum(10+c for _,_,c in path) == original[x]
    decisions = []
    paths = {}
    spread = {}
    smallest = None
    for x,row in rows.items():
        selected, index, cost = mode[x]
        original_scores = {y:c+original[y] for y,_,c in row}
        best = min(original_scores.values())
        larger = [v for v in original_scores.values() if v>best]
        gap = (min(larger)-best)/10 if larger else math.inf
        mismatch = {y:score[y]-original[y]/10 for y,_,_ in row}
        spread[x] = max(mismatch.values())-min(mismatch.values())
        magnitude = max(abs(d) for d in mismatch.values())
        loss = (cost+original[selected]-best)/10
        for y in original_scores:
            if original_scores[y] == best:
                assert -1e-12 <= loss <= mismatch[y]-mismatch[selected]+1e-12
        numeric_scores = sorted(c/10 + score[y] for y,_,c in row)
        candidates = {y for y,_,_ in row if not (band[x][selected].b < band[x][y].a)}
        if len(row)==1:
            kind = 'singleton'
        elif len(candidates)==1:
            kind = 'unique'
            distance = numeric_scores[1]-numeric_scores[0]
            if smallest is None or distance < smallest['difference']:
                smallest = {'model':name,'weights_tenths':weights,'state':format(x,f'0{net.n}b'),'difference':distance}
        else:
            # Equal-cost edges exchanged by complementing bit 2 have equal
            # desirability because this permutation preserves the update, target and costs.
            flip = 1 << (net.n-2)
            assert name == 'alternating_target' and candidates == {0,flip}
            assert all(net.update[s^flip] == (net.update[s]^flip) for s in range(2**net.n))
            assert {t^flip for t in net.target} == net.target
            assert len({c for y,_,c in row if y in candidates}) == 1
            kind = 'symmetric_tie'
        path = paths[x] = rollout(net,mode,x)
        total = sum(10+c for _,_,c in path)
        decisions.append({'model':name,'budget':budget if name=='cyclin_mutant' else 2,
                          'weights_tenths':','.join(map(str,weights)) if name in ('and_gate','shift_or') else '',
                          'state':format(x,f'0{net.n}b'),'node_flips':','.join(map(str,net.actions[index][0])),
                          'successor':selected,'original_cost':original[x]/10,'modal_total_cost':total/10,
                          'gap':gap,'mismatch_range':spread[x],'mismatch_magnitude':magnitude,
                          'range_test':gap>spread[x]+1e-9,'magnitude_test':gap>2*magnitude+1e-9,
                          'first_flip_loss':loss,'descent_tenths':original[x]-original[selected],
                          'entry_time':len(path),'mode':kind})
    minimum_drop = min(d['descent_tenths'] for d in decisions)
    for d, (x,path) in zip(decisions, paths.items()):
        assert d['modal_total_cost']-d['original_cost'] <= sum(spread[s] for s,_,_ in path)+1e-10
        if minimum_drop>0:
            assert len(path) <= (original[x]+minimum_drop-1)//minimum_drop
    desc = {'states':len(rows),'actions':len(net.actions),'distinct_edges':sum(map(len,rows.values())),
            'optimal_modal_actions':sum(d['first_flip_loss']==0 for d in decisions),
            'minimum_value_drop_tenths':minimum_drop,'bellman_fixed_sweep':fixed,
            'alternative_representative_differences':representative_differences}
    if name == 'cyclin_mutant' and budget==1:
        desc['phenotype'] = phenotype(net,mode,paths)
    return decisions, desc, smallest


def smoothing():
    rows = compress(raw_rows(network('shift_or')))
    baseline = None
    results = []
    for epsilon in (0, 1e-6, 1e-4, 1e-3, .01):
        probs = kernel(rows,epsilon)
        z = desirability(probs)
        mode = {}
        for x,row in rows.items():
            p = dict(probs[x])
            assert set(p) == {y for y,_,_ in row} and min(p.values())>0
            mode[x] = choose(row,lambda e: -math.log(p[e[0]])-math.log(z[e[0]]))
        if baseline is None:
            baseline, original_mode = z, mode
        change = max(abs(z[x]-baseline[x]) for x in rows)
        bound = epsilon/math.expm1(1)
        assert change <= bound+1e-14 and original_mode == mode
        results.append({'smoothing':epsilon,'max_desirability_change':change,'bound':bound})
    return results


def totals(records):
    return {'decisions':len(records),'range_test':sum(r['range_test'] for r in records),
            'magnitude_test':sum(r['magnitude_test'] for r in records),
            'infinite_gaps':sum(math.isinf(r['gap']) for r in records),
            'positive_first_flip_loss':sum(r['first_flip_loss']>0 for r in records),
            'target_entries':sum(r['entry_time']>0 for r in records),
            'optimal_trajectories':sum(r['modal_total_cost']==r['original_cost'] for r in records),
            'strictly_decreasing_edges':sum(r['descent_tenths']>0 for r in records),
            'mode_classification':dict(Counter(r['mode'] for r in records))}


def main():
    if not __debug__:
        raise RuntimeError('Run without Python optimization to enable all numerical checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions',type=Path,help='Write state-level diagnostics as CSV')
    args = parser.parse_args()
    iv.dps = 40
    decisions = []
    sweep = []
    regions = []
    margins = []
    summaries = {}
    for name in SMALL:
        records, stats, margin = study(name)
        summaries[name] = stats
        if name != 'modified_fixed_point':
            decisions.extend(records)
            regions.append(stats)
            if margin:
                margins.append(margin)
    for name in ('and_gate','shift_or'):
        for weights in itertools.product(GRID, repeat=2):
            records, stats, margin = study(name, weights)
            decisions.extend(records)
            sweep.extend(records)
            regions.append(stats)
            if margin:
                margins.append(margin)
        summaries[name] = {k:stats[k] for k in ('states','actions','distinct_edges')}
    for budget in (1,2):
        records, stats, margin = study('cyclin_mutant', budget=budget)
        decisions.extend(records)
        regions.append(stats)
        summaries[f'cyclin_mutant_budget_{budget}'] = stats
        margins.append(margin)
    all_stats = totals(decisions)
    assert (len(regions), len(decisions), all_stats['range_test'], all_stats['magnitude_test'],
            all_stats['optimal_trajectories']) == (133,1682,1051,458,1660)
    assert all(not r['range_test'] or r['first_flip_loss']==0 for r in decisions)
    assert all(not r['magnitude_test'] or r['range_test'] for r in decisions)
    assert sum(r['alternative_representative_differences'] for r in regions) == 0
    strict = [region for region in regions if region['minimum_value_drop_tenths']>0]
    result = {'models':summaries,'smoothing':smoothing(),'weight_grid':totals(sweep),
              'configurations':len(regions),'overall':all_stats,'strict_descent_regions':len(strict),
              'starts_in_strict_descent_regions':sum(r['states'] for r in strict),
              'smallest_positive_score_separation':min(margins,key=lambda v:v['difference'])}
    if args.decisions:
        with args.decisions.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=decisions[0].keys())
            writer.writeheader()
            writer.writerows(decisions)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
