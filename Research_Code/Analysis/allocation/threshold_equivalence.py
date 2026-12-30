"""Check the interior-target equivalence against explicit list reconstruction."""
from itertools import product, combinations
from boundary_check import full
import csv
from pathlib import Path
levels=['Count','First threshold','Second threshold','Both thresholds','Full register']
totals=[[0,0,0,0] for _ in levels]
bands=0
pairs=matches=left_only=right_only=0
for n in range(1,8):
    order=list(range(n))
    for labels in product('ON',repeat=n):
        orig={i for i,c in enumerate(labels) if c=='O'}
        new=[i for i in order if i not in orig]
        for f in range(len(orig)+1):
            for m in range(1,len(new)):
                results=[]
                for subset in combinations(sorted(orig),f):
                    H=set(subset)
                    cuts=tuple(i+1+sum(b>i for b in H) for i in new[m-1:m+1])
                    signs=tuple(full(order,orig,H,k,m) for k in range(f+m,len(orig)+m+1))
                    inferred=(f+m+signs.count('expand'),len(orig)+m+1-signs.count('restrict'))
                    if cuts!=inferred: raise AssertionError((labels,H,m))
                    results.append((cuts,signs))
                for (a,x),(b,y) in combinations(results,2):
                    if (a==b)!=(x==y):raise AssertionError((labels,f,m))
                    for acc,indistinguishable in zip(totals,[True,a[0]==b[0],a[1]==b[1],a==b,False]):
                        acc[0]+=indistinguishable
                        acc[1]+=indistinguishable and x!=y
                        acc[2]+=not indistinguishable and x==y
                        acc[3]+=indistinguishable and any({i,j}=={'expand','restrict'} for i,j in zip(x,y))
                    for i in range(len(x)):
                        for j in range(i,len(x)):
                            start=f+m+i
                            stop=f+m+j+1
                            clipped=lambda v:tuple(min(stop,max(start,t)) for t in v)
                            assert (clipped(a)==clipped(b))==(x[i:j+1]==y[i:j+1])
                            bands+=1
                    pairs+=1
                    matches+=a==b
                    left_only+=a[0]==b[0] and a[1]!=b[1]
                    right_only+=a[1]==b[1] and a[0]!=b[0]
print('pairs',pairs,'equal_profiles',matches,'same_first_only',left_only,'same_second_only',right_only,'mismatches',0)

if Path('output').is_dir():
    with open('output/representations.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['representation','merged','incorrect_merge','unnecessary_split','strict_conflict'])
        writer.writerows([[key,*row] for key,row in zip(levels,totals)])
    Path('output/interval_queries.txt').write_text(str(bands))
print('Capacity windows',bands,totals)
