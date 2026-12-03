#!/usr/bin/env python3
"""Self-time breakdown below the outermost frames matching a pattern (macOS `sample` call graph).

Usage: python3 profile_breakdown.py <file.sample.txt> <pattern>
"""
import sys, re
sys.path.insert(0, __import__('os').path.dirname(__file__))
from profile_agg import parse, main_thread
from collections import Counter
path, pat = sys.argv[1], sys.argv[2]
sub = main_thread(parse(path)); total = sub[0][1]
# for each node matching pat (outermost), aggregate leaf-ish categories of all descendants by self samples
parents=[];stack=[]
for k,(d,_,_) in enumerate(sub):
    while stack and sub[stack[-1]][0]>=d: stack.pop()
    parents.append(stack[-1] if stack else None); stack.append(k)
child=Counter()
for k,p in enumerate(parents):
    if p is not None: child[p]+=sub[k][1]
def anc_match(k):
    p=parents[k]
    while p is not None:
        if pat in sub[p][2]: return True
        p=parents[p]
    return False
def short(s):
    for key,name in [('malloc','malloc'),('free','free'),('memmove','memmove'),('memset','memset'),('InnerCache','MultiIndexCache get/insert'),('hash','hash'),('Hash','hash'),('Arc','Arc'),('spec_from_iter','Vec collect'),('slice_site','slice_site'),('SourceState','SourceState self'),('evaluate','TTCache evaluate'),('dot','dot/gemm'),('gemm','dot/gemm')]:
        if key in s: return name
    m=re.search(r'([A-Za-z_]{4,})(?:Cs|E|$)', s); return s[:60]
tot=0; cat=Counter()
for k,(d,c,s) in enumerate(sub):
    if anc_match(k) or pat in s:
        if pat in s and not anc_match(k): tot+=c
        selfc=c-child[k]
        if selfc>0 and (anc_match(k) or pat in s): cat[short(s)]+=selfc
print(f"{pat}: {tot} of {total} samples ({100*tot/total:.1f} %)")
for n,v in cat.most_common(12): print(f"  {100*v/max(tot,1):5.1f} % of it  {n}")
