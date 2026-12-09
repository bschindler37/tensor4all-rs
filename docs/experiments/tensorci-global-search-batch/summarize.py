import csv, sys
from collections import defaultdict
B=[(1,1),(2,15),(16,31),(32,63),(64,255),(256,1023),(1024,10**9)]
rows=defaultdict(list); meta={}
for f in sys.argv[1:]:
    for r in csv.DictReader(open(f)):
        k=(r['case'],r['shape'],r['impl']); rows[k].append((int(r['call_size']),int(r['calls'])))
        meta[k]=(r['rank'],r['sweeps'],r['distinct_points'])
print("case shape impl | rank sweeps points | calls | points in batch >=2 >=16 >=32 >=64 (% of points) | calls of size 1")
for k in sorted(rows):
    h=rows[k]; pts=sum(s*c for s,c in h); calls=sum(c for s,c in h)
    share=lambda t: 100*sum(s*c for s,c in h if s>=t)/pts
    ones=sum(c for s,c in h if s==1)
    print(f"{k[0]:14s} {k[1]} {k[2]:5s} | {meta[k][0]:>3} {meta[k][1]:>2} {pts:7d} | {calls:6d} | {share(2):5.1f} {share(16):5.1f} {share(32):5.1f} {share(64):5.1f} | {ones}")
