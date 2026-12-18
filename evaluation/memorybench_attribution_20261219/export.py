"""Publish only categorical diagnostic outcomes. Keep input traces and reviews private."""
import argparse
import csv
import json
import random
from pathlib import Path

from controls import controls
from real import DOMS


def read(path):
    with path.open(encoding='utf-8') as f:
        yield from map(json.loads, f)


def project(root, runs, out):
    actual = {r['id']: r for r in read(root / 'real.jsonl')}
    events = {(r['topic'], r['meta']['feedback_ref']): r for r in actual.values()}
    ctrl = {r['id']: r for r in controls()}
    ids = sorted({r['id'] for r in read(runs[0] / 'decisions.jsonl') if 'gold' not in r})
    random.SystemRandom().shuffle(ids)
    aliases = {k: f'p{n:03}' for n, k in enumerate(ids, 1)}
    reviews = {}
    if (root / 'labels.jsonl').exists():
        def verdicts(name):
            with (root / name).open(encoding='utf-8') as f:
                return {int(t[0]): t[1] for t in (line.strip().split('\t') for line in f)}
        a, b = verdicts('review_a.tsv'), verdicts('review_b.tsv')
        for r in read(root / 'labels.jsonl'):
            pair = a[r['seq']], b[r['seq']]
            assert set(pair) <= {'write', 'execute', 'select', 'unknown'}
            reviews[r['id']] = pair
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'panel.csv').open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['id', 'topic', 'path', 'shown', 'direct', 'used', 'same_request', 'review_a', 'review_b'])
        for k in ids:
            row = actual[k]
            assert row['topic'] in DOMS
            items = row['trace']['items']
            direct = [i['id'] for i in items if i['delivered']]
            used = [i['id'] for i in items if row['meta']['refs'][i['id']] in row['meta']['used_refs']]
            known = [i['id'] for i in items]
            assert set(known) <= {'R1', 'R2', 'R3', 'R4'}
            def matched(slot):
                return any(events[row['topic'], s.split(':')[0]]['request'] == row['request']
                           for s in row['meta']['sources'][slot])
            path = 'direct' if direct else 'indirect' if row['meta']['used'] else 'candidates' if items else 'no_item'
            w.writerow([aliases[k], row['topic'], path, len(items), ' '.join(direct), ' '.join(used),
                        ' '.join(filter(matched, known)), *reviews.get(k, ('', ''))])
    with (out / 'decisions.csv').open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['round', 'model', 'id', 'arm', 'donor', 'cause', 'slot', 'compatible'])
        for n, run in enumerate(runs):
            entries = []
            for r in read(run / 'decisions.jsonl'):
                key = r['id']
                tag = aliases[key] if key in actual else ctrl[key]['id']
                arm = r['arm']
                assert arm in ('feedback', 'selection', 'full', 'base', 'base_swap', 'quotes', 'quotes_swap', 'quoted')
                p = r.get('prediction', {})
                cause = p.get('cause', 'failed')
                assert cause in ('write', 'select', 'execute', 'unknown', 'failed')
                slot = p.get('ref', '')
                if key in ctrl:
                    trace = ctrl[key]['trace']
                else:
                    trace = actual[key]['trace']
                valid = {i['id'] for i in trace['items']} if trace else set()
                entries.append((n // 2 + 1, ('4B', '9B')[n % 2], tag, arm,
                                aliases[r['donor']] if 'donor' in r else '', cause,
                                slot if slot in valid or not slot else 'other', int(bool(r.get('compatible')))))
            w.writerows(sorted(entries))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Private folder containing real.jsonl and optional review files')
    p.add_argument('out', type=Path)
    p.add_argument('runs', type=Path, nargs=4, help='Run folders in round order, 4B before 9B')
    args = p.parse_args()
    project(args.root, args.runs, args.out)
