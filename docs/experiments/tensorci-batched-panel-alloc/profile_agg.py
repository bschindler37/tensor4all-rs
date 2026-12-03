#!/usr/bin/env python3
"""Inclusive and self sample counts from a macOS `sample` call graph (main thread only).

Usage: python3 profile_agg.py <file.sample.txt[.gz]> [pattern ...]

Inclusive count of a pattern: the samples of every stack frame whose symbol contains the pattern,
excluding frames that already have a matching ancestor (no double counting under recursion).
Self count of a symbol: its samples minus those of its direct children.
"""
import gzip, re, sys
from collections import Counter

LINE = re.compile(r"^(?P<indent>[\s+!:|]*)(?P<count>\d+)\s+(?P<sym>.+?)\s+\(in ")


def parse(path):
    nodes, in_graph = [], False
    opener = gzip.open if path.endswith(".gz") else open
    for raw in opener(path, "rt", errors="replace"):
        if raw.startswith("Call graph:"):
            in_graph = True
            continue
        if not in_graph:
            continue
        if raw.strip() == "" and nodes:
            break
        m = LINE.match(raw.rstrip("\n"))
        if m:
            nodes.append((len(m.group("indent")), int(m.group("count")), m.group("sym")))
    return nodes


def main_thread(nodes):
    top = min(d for d, _, _ in nodes)
    starts = [i for i, n in enumerate(nodes) if n[0] == top]
    best = max(starts, key=lambda i: nodes[i][1])
    end = next((i for i in starts if i > best), len(nodes))
    return nodes[best:end]


def main():
    path, pats = sys.argv[1], sys.argv[2:]
    sub = main_thread(parse(path))
    total = sub[0][1]
    parents = []  # parent index per node
    stack = []
    for k, (d, _, _) in enumerate(sub):
        while stack and sub[stack[-1]][0] >= d:
            stack.pop()
        parents.append(stack[-1] if stack else None)
        stack.append(k)
    selfc = Counter()
    child_sum = Counter()
    for k, p in enumerate(parents):
        if p is not None:
            child_sum[p] += sub[k][1]
    for k, (_, c, s) in enumerate(sub):
        selfc[s] += c - child_sum[k]

    def inclusive(pat):
        n = 0
        for k, (_, c, s) in enumerate(sub):
            if pat not in s:
                continue
            p, covered = parents[k], False
            while p is not None:
                if pat in sub[p][2]:
                    covered = True
                    break
                p = parents[p]
            if not covered:
                n += c
        return n

    print(f"main thread samples: {total}")
    for pat in pats:
        n = inclusive(pat)
        print(f"{100 * n / total:5.1f} %  {n:7d}  {pat}")
    print("\ntop self:")
    for s, v in selfc.most_common(20):
        print(f"{100 * v / total:5.1f} %  {v:7d}  {s[:120]}")


if __name__ == "__main__":
    main()
