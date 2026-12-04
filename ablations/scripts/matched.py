"""Pareto frontier and bounded interpolation for the LM1B ablations."""
import glob
import json

GAP = 0.15


def points(patterns, nfe):
    pts = []
    for pat in patterns:
        for f in glob.glob(pat):
            pts += [(r['entropy'], r['gen_ppl']) for r in json.load(open(f))['rows']
                    if r['nfe'] == nfe]
    return pts


def pareto(pts):
    front, best = [], float('inf')
    for h, p in sorted(pts, key=lambda x: (-x[0], x[1])):
        if p < best:
            front.append((h, p))
            best = p
    return sorted(front)


def at(front, h):
    for (h0, p0), (h1, p1) in zip(front, front[1:]):
        if h0 <= h <= h1 and h1 - h0 < GAP:
            return p0 + (p1 - p0) * (h - h0) / (h1 - h0) if h1 > h0 else min(p0, p1)
    for h0, p0 in front:
        if abs(h0 - h) < 1e-9:
            return p0
    return None
