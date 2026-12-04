"""summarize completed frontier points without a repetition eligibility cutoff."""
import argparse
import json
from pathlib import Path
import time

TARGETS = [4.0, 4.1, 4.2, 4.3]


def frontier(rows):
    points = list({(r['entropy'], r['gen_ppl']) for r in rows})
    return sorted(p for p in points if not any(
        q[0] >= p[0] and q[1] <= p[1] and q != p for q in points))


def interpolate(points, entropy):
    for h, ppl in points:
        if abs(h - entropy) < 1e-9:
            return {'gen_ppl': ppl, 'endpoints': [[h, ppl]]}
    for low, high in zip(points, points[1:]):
        if low[0] < entropy < high[0] and high[0] - low[0] <= 0.15 + 1e-9:
            weight = (entropy - low[0]) / (high[0] - low[0])
            return {'gen_ppl': low[1] * (1 - weight) + high[1] * weight,
                    'endpoints': [list(low), list(high)]}
    return None


def summarize(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    status = json.loads((root / 'status.json').read_text())
    result = {'protocol': 'all settings eligible; no adjacent-repetition cutoff; linear interpolation only across entropy gaps <=0.15',
              'status': status, 'arms': {}}
    lines = ['# Independent ril ablations: live evaluation summary', '',
             'Only saved evaluation points are summarized. A training-only arm has no frontier yet. Missing cells are not extrapolated. Results are from one training seed.', '']
    for policy in ['false', 'true']:
        lines += [f'## Learned-quality commitment: {policy}', '',
                  '| Arm | State | NFE | Entropy range | H=4.0 | H=4.1 | H=4.2 | H=4.3 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for arm in manifest['arms']:
            records = []
            inputs = []
            for path in sorted((root / arm).glob(f'{arm}_phi{policy}_*.json')):
                try:
                    records += json.loads(path.read_text())['rows']
                    inputs.append(str(path))
                except json.JSONDecodeError:
                    continue
            state = status.get(arm, {}).get('state', 'unknown')
            dest = result['arms'].setdefault(arm, {})[policy] = {'inputs': inputs, 'nfe': {}}
            for nfe in [1, 2, 4, 8, 16]:
                rows = [r for r in records if r['nfe'] == nfe]
                points = frontier(rows)
                cells = {str(h): interpolate(points, h) for h in TARGETS}
                dest['nfe'][str(nfe)] = {'observations': len(rows), 'frontier': points, 'matched_entropy': cells}
                span = f'{points[0][0]:.2f}–{points[-1][0]:.2f}' if points else '–'
                values = [f"{cells[str(h)]['gen_ppl']:.1f}" if cells[str(h)] else '–' for h in TARGETS]
                lines.append('| ' + ' | '.join([arm, state, str(nfe), span, *values]) + ' |')
        lines.append('')
    for filename, content in [('summary.json', json.dumps(result, indent=2)), ('summary.md', '\n'.join(lines))]:
        temporary = root / (filename + '.tmp')
        temporary.write_text(content)
        temporary.replace(root / filename)
    return bool(status) and all(item['state'] in ['complete', 'failed'] for item in status.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        done = summarize(args.root)
        if done or not args.watch:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
