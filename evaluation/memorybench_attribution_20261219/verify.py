"""Recompute the published attribution comparisons from categorical outcomes only."""
import csv
import json
from collections import Counter
from pathlib import Path

from controls import controls

DATA = Path(__file__).resolve().parent / 'data'
POS = {'write', 'select', 'execute'}
MODELS = ('4B', '9B')


def load(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


def read(name):
    with (DATA / name).open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def main():
    phase1 = load('summary.json')
    phase2 = load('perturbed_summary.json')
    panel = {r['id']: r for r in read('panel.csv')}
    rows = list(read('decisions.csv'))
    results = {(r['model'], r['id'], r['arm']): r for r in rows}
    assert len(rows) == len(results)
    coverage = load('coverage.json')['total']
    print('Services, text feedback, selectable:', *(coverage[k] for k in ('events', 'text', 'selectable')))
    groups = Counter(r['path'] for r in panel.values())
    assert groups['direct'] == coverage['selected'] and groups['indirect'] == coverage['only_ground']
    print('Panel:', len(panel), groups)
    print('Direct with exact request match:', sum(bool(set(r['direct'].split()) & set(r['same_request'].split()))
                                                  for r in panel.values()))

    def outcome(m, k, a, raw=False):
        r = results[m, k, a]
        if r['cause'] == 'failed':
            return ('failed', '')
        if not raw and r['compatible'] == '0':
            return ('invalid', '')
        return r['cause'], r['slot']

    def joint(k, a):
        x, y = (outcome(m, k, a) for m in MODELS)
        if 'failed' in (x[0], y[0]):
            return ('failed', '')
        return x if x == y else ('different', '')

    def paired(fn, first, second, ref):
        pairs = [(fn(k, first), fn(k, second)) for k in panel]
        complete = [(x, y) for x, y in pairs if 'failed' not in (x[0], y[0])]
        values = (len(complete), sum(x[0] in POS for x, y in complete),
                  sum(y[0] in POS for x, y in complete),
                  sum(x == y and x[0] in POS for x, y in complete))
        assert values == tuple(ref[k] for k in ('valid_pairs', 'original_n', 'swapped_n', 'identical_positive'))
        print(f'{first} vs {second} (complete, first, second, unchanged positive):', values)

    for m, baseline, changed in zip(MODELS, phase1['runs'].values(), phase2['runs'].values()):
        print('\nQwen3.5-' + m)
        for a in ('feedback', 'selection', 'full'):
            dist = Counter(outcome(m, k, a, a == 'feedback')[0] for k in panel)
            ref = baseline['actual'][a]['total']['raw' if a == 'feedback' else 'checked']
            assert dist == Counter({('failed' if k == 'error' else k): v for k, v in ref.items()})
            print(a, 'positives / completed:', sum(dist[c] for c in POS), '/', len(panel) - dist['failed'])
        paired(lambda k, a: outcome(m, k, a), 'full', 'base', changed['repeat'])
        for a in ('base', 'quotes'):
            paired(lambda k, arm: outcome(m, k, arm), a, a + '_swap', changed[a])
            donors = {k: results[m, k, a + '_swap']['donor'] for k in panel}
            assert set(donors.values()) == set(panel)
            assert all(k != d and panel[k]['topic'] == panel[d]['topic']
                       and results['4B', k, 'base_swap']['donor'] == d for k, d in donors.items())
        for a in ('full', 'quoted'):
            ref = baseline['control']['full'] if a == 'full' else changed['control']
            hits = Counter()
            triples = Counter()
            raw = Counter()
            for c in controls():
                expected = c['gold'], c['gold_ref']
                match = outcome(m, c['id'], a) == expected
                hits[c['variant']] += match
                if c['gold'] in POS:
                    triples[c['group']] += match
                label, slot = outcome(m, c['id'], a, True)
                raw[c['variant'], label, bool(slot)] += 1
            assert all(hits[v] == ref[v]['exact'] for v in hits)
            complete = sum(n == 3 for n in triples.values())
            assert complete == (ref['all3'] if a == 'full' else changed['complete'])
            print('Controls', a, dict(hits), 'all three:', complete)
            if a == 'quoted':
                print('Before checks (variant, predicted, non-empty slot):', dict(raw))

    agree = Counter(joint(k, 'full')[0] for k in panel if joint(k, 'full')[0] in POS)
    assert agree == phase1['agreement']['full']['total']['same']
    print('\nJoint first round:', agree)
    reviews = Counter('/'.join((joint(k, 'full')[0], r['review_a'], r['review_b']))
                      for k, r in panel.items() if r['review_a'])
    assert reviews == phase2['review']
    print('Blind reviews:', reviews)
    for a in ('base', 'quotes'):
        paired(joint, a, a + '_swap', phase2['joint'][a])
    paths = Counter()
    for k, r in panel.items():
        label, slot = joint(k, 'quotes')
        if label in POS:
            paths[label, 'direct' if slot in r['direct'].split() else
                  'used' if slot in r['used'].split() else 'candidate'] += 1
    print('Joint quoted diagnoses by slot:', paths)


if __name__ == '__main__':
    main()
