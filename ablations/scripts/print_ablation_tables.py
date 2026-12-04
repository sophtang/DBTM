"""Rebuild LM1B ablation tables from the per-setting evaluation JSON files."""

import argparse
from pathlib import Path

from matched import at, pareto, points

LOSS_ARMS = {
    'Full DBTM': 'C2FIN',
    'Transport off': 'E2B',
    'Pure x1': 'E2C',
    'No anchor': 'E2D',
    'Anchor 0.82': 'E2E',
}
RIL_ARMS = {
    'Default': 'commit',
    'Target temperature 1.0': 'e5temp',
    'Independent coupling': 'e5indep',
    'Rollout count 2': 'e5k2',
}
TRANSPORT_ARMS = {
    'DBTM + RIL': 'ORIG',
    'T0-RIL': 'T0ril',
    'T0': 'T0',
    'X1': 'X1',
}
NFES = (1, 2, 4, 8, 16)


def read_frontier(directory, arm, nfe):
    samples = points([str(directory / f'{arm}_*.json')], nfe)
    if not samples:
        raise ValueError(f'No {arm} evaluation at NFE {nfe} in {directory}')
    return pareto(samples)


def nearest(frontier, target):
    return min(frontier, key=lambda point: (abs(point[0] - target), point[1]))


def cell(point):
    entropy, perplexity = point
    return f'{perplexity:.1f} ({entropy:.2f})'


def print_row(label, cells):
    print('| ' + ' | '.join([label, *cells]) + ' |')


def print_header(nfes, include_max=False):
    labels = [str(nfe) for nfe in nfes]
    if include_max:
        labels.append('Max entropy')
    print_row('Arm', labels)
    print_row('---', ['---:'] * len(labels))


def loss_table(directory):
    nfes, targets = (1, 2, 8, 16), (4.00, 4.10, 4.00, 4.00)
    print_header(nfes)
    for name, arm in LOSS_ARMS.items():
        cells = []
        for nfe, target in zip(nfes, targets):
            frontier = read_frontier(directory, arm, nfe)
            if arm == 'E2C' and nfe in (1, 2):
                # The lower-entropy branch has collapsed to repetitive samples.
                point = frontier[-1]
            else:
                interpolated = at(frontier, target)
                point = (target, interpolated) if interpolated is not None else nearest(frontier, target)
            cells.append(cell(point))
        print_row(name, cells)


def ril_table(directory):
    print_header(NFES[1:], include_max=True)
    for name, arm in RIL_ARMS.items():
        frontiers = [read_frontier(directory, arm, nfe) for nfe in NFES]
        cells = [cell(nearest(frontier, 4.10)) for frontier in frontiers[1:]]
        cells.append(f'{max(frontier[-1][0] for frontier in frontiers):.2f}')
        print_row(name, cells)


def attribution_table(directory, e2_directory, mdlm):
    # Common targets selecting the measured points reported in the revised tables.
    targets = (4.06, 4.10, 4.05, 3.95, 3.91) if mdlm else (4.04, 4.07, 4.00, 3.90, 3.85)
    print_header(NFES)
    sources = {'DBTM': (e2_directory, 'C2FIN'), 'MDLM': (directory, 'MDLM_qfalse')} if mdlm else {
        name: (directory, arm) for name, arm in TRANSPORT_ARMS.items()
    }
    for name, (source, arm) in sources.items():
        selected = [nearest(read_frontier(source, arm, nfe), target)
                    for nfe, target in zip(NFES, targets)]
        print_row(name, [cell(point) for point in selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', choices=('loss', 'ril', 'transport', 'mdlm'))
    parser.add_argument('results', type=Path)
    parser.add_argument('--e2-results', type=Path, help='Loss-ablation results for the DBTM control')
    args = parser.parse_args()

    if args.table == 'loss':
        loss_table(args.results)
    elif args.table == 'ril':
        ril_table(args.results)
    else:
        if args.table == 'mdlm' and args.e2_results is None:
            parser.error('--e2-results is required for the MDLM table')
        attribution_table(args.results, args.e2_results, mdlm=args.table == 'mdlm')


if __name__ == '__main__':
    main()
