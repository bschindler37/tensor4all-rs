#!/usr/bin/env python3
"""Aggregate `sample` call graphs (main thread) into cost buckets. Usage: profile_agg.py FILE ROOT_SUBSTR [--leaves N]"""
import re, sys
from collections import Counter

LINE = re.compile(r"^(?P<pre>[ +!:|]*?)(?P<n>\d+) (?P<fn>.+?)  \(in (?P<lib>[^)]*)\)")


def parse(path):
    """Return list of nodes: dict(n, fn, lib, depth, parent, children_sum)."""
    nodes, stack = [], []
    on = False
    for line in open(path, errors="replace"):
        if line.startswith("Call graph:"):
            on = True
            continue
        if on and line.startswith("Total number in stack"):
            break
        if not on:
            continue
        m = LINE.match(line)
        if not m:
            continue
        depth = len(m["pre"])
        while stack and nodes[stack[-1]]["depth"] >= depth:
            stack.pop()
        node = dict(n=int(m["n"]), fn=m["fn"], lib=m["lib"], depth=depth, parent=stack[-1] if stack else None, kids=0)
        if stack:
            nodes[stack[-1]]["kids"] += node["n"]
        nodes.append(node)
        stack.append(len(nodes) - 1)
    return nodes


def chain_of(nodes, i):
    out = []
    while i is not None:
        out.append(nodes[i])
        i = nodes[i]["parent"]
    return out  # self first


def subtree_selfs(nodes, root_pred):
    """Yield (index) of nodes under the first node matching root_pred, with self counts. Root = shallowest match."""
    roots = [i for i, n in enumerate(nodes) if root_pred(n["fn"])]
    # keep shallowest matches only (not nested in another match)
    keep = [i for i in roots if not any(root_pred(a["fn"]) for a in chain_of(nodes, nodes[i]["parent"]))]
    return keep


def descendants(nodes, roots):
    rs = set(roots)
    for i, n in enumerate(nodes):
        a = n["parent"]
        while a is not None:
            if a in rs:
                yield i
                break
            a = nodes[a]["parent"]
    yield from roots


BUCKETS = ["SVD/QR kernels", "GEMM arithmetic", "contraction setup / permute / copies", "truncation copies (index_select)",
           "DynIndex creation", "graph + validation bookkeeping", "malloc/free/zeroing", "other"]


def is_alloc(n):
    return (n["lib"] in ("libsystem_malloc.dylib",) or n["fn"] in ("_platform_memset", "DYLD-STUB$$_platform_memset")
            or any(k in n["fn"] for k in ("___rdl_alloc", "___rust_alloc", "rust_no_alloc_shim", "DYLD-STUB$$free", "DYLD-STUB$$malloc", "DYLD-STUB$$calloc")))


def rule(fn):
    """Bucket for a function name, or None."""
    if "index_select" in fn:
        return 3
    if any(k in fn for k in ("DynIndex", "new_bond", "new_dyn", "next_index_id", "IndexId")):
        return 4
    if "nano_gemm" in fn or "6matmul" in fn or "matmul" in fn or "gemm" in fn:
        return 1
    if any(k in fn for k in ("tenferro_linalg", "tlinalg", "colmat6linalg")):
        return 0
    if any(k in fn for k in ("contract_pair", "permute", "gather_dense", "einsum", "host_dense", "col_major", "from_dense", "to_vec",
                              "Matrix", "tensor4all_simplett", "memmove", "memcpy", "copy")):
        return 2
    if any(k in fn for k in ("chain_layout", "replace_", "set_edge", "petgraph", "hash", "Hasher", "sweep_edge_with", "canonicalize",
                              "validate", "node_index", "connection", "left_inds", "TreeTN")):
        return 5
    return None


def classify(nodes, i):
    """(bucket, owner_bucket): owner is the bucket of the nearest non-alloc ancestor, for malloc samples."""
    n = nodes[i]
    if is_alloc(n):
        a = n["parent"]
        while a is not None:
            if not is_alloc(nodes[a]):
                r = rule(nodes[a]["fn"])
                if r is not None:
                    return 6, r
            a = nodes[a]["parent"]
        return 6, 7
    a = i
    while a is not None:
        r = rule(nodes[a]["fn"])
        if r is not None:
            return r, None
        a = nodes[a]["parent"]
    return 7, None


def buckets(path, roots_substr):
    nodes = parse(path)
    pred = lambda f: any(r in f for r in roots_substr)
    roots = subtree_selfs(nodes, pred)
    total = sum(nodes[i]["n"] for i in roots)
    b, owner = Counter(), Counter()
    for i in descendants(nodes, roots):
        n = nodes[i]
        s = n["n"] - n["kids"]
        if s <= 0:
            continue
        k, o = classify(nodes, i)
        b[k] += s
        if o is not None:
            owner[o] += s
    return total, b, owner


INCLUSIVE = [("`host_dense_permuted` (element-wise permute, `Vec` per element)", "host_dense_permuted"),
             ("forward QR: `qr_with_on_session`", "qr_with_on_session"),
             ("backward SVD: `svd_for_factorize_on_session`", "svd_for_factorize_on_session"),
             ("`index_select_on_session` (truncation)", "index_select_on_session"),
             ("`contract_pair_on_session` / `contract_session`", "contract_session"),
             ("`sweep_edge_with` frames (incl. everything inside)", "sweep_edge_with")]

ROOTS = {"chain": ["compress_chain_on_session"], "simplett": ["compress_chain_cores_mut"],
         "conv": ["tensor_train_to_treetn", "treetn_to_tensor_train"]}


def inclusive(path, roots_substr, key):
    nodes = parse(path)
    roots = subtree_selfs(nodes, lambda f: any(r in f for r in roots_substr))
    total = sum(nodes[i]["n"] for i in roots)
    top = [i for i in descendants(nodes, roots) if key in nodes[i]["fn"]
           and not any(key in a["fn"] for a in chain_of(nodes, nodes[i]["parent"]) if a is not None)]
    return 100 * sum(nodes[i]["n"] for i in set(top)) / total


def main():
    """profile_agg.py SAMPLE_DIR : reads SAMPLE_DIR/s_<arm>_<chi>.txt and times.csv, prints markdown tables.

    Malloc/free/zeroing samples are charged to the nearest non-allocator ancestor's bucket (the table shows
    the allocator total separately)."""
    d = sys.argv[1]
    times = {}
    for line in open(f"{d}/times.csv"):
        arm, chi, n, avg = line.strip().split(",")
        times[(arm, int(chi))] = (int(n), float(avg))
    for chi in (2, 8, 32, 128):
        print(f"\n#### chi = {chi}\n")
        print("| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |")
        print("|---|---|---|---|")
        arms = ("simplett", "chain", "conv")
        res = {arm: buckets(f"{d}/s_{arm}_{chi}.txt", ROOTS[arm]) for arm in arms}
        for k in range(8):
            if k == 6:
                continue
            cells = []
            for arm in arms:
                total, b, owner = res[arm]
                cells.append(f"{100*(b[k] + owner[k])/total:.0f}")
            print(f"| {BUCKETS[k]} | " + " | ".join(cells) + " |")
        print("| *memo: malloc/free/zeroing, all owners (included above)* | " + " | ".join(f"{100*res[a][1][6]/res[a][0]:.0f}" for a in arms) + " |")
        for label, key in INCLUSIVE:
            print(f"| *incl.* {label} | " + " | ".join(f"{inclusive(f'{d}/s_{a}_{chi}.txt', ROOTS[a], key):.0f}" for a in arms) + " |")
        print("| **ms per call** | " + " | ".join(f"{times[(a, chi)][1]:.3f}" for a in arms) + " |")
        print("| samples | " + " | ".join(str(res[a][0]) for a in arms) + " |")


if __name__ == "__main__":
    main()
