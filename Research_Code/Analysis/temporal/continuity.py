"""Decomposition of original exits and displaced bookings."""
from pathlib import Path
import csv
from itertools import permutations,combinations
root=Path(__file__).resolve().parent
def split(k,x,h,e0,e,b):
    # x original exits, h protected appointments, b of them absent before protection.
    u=k-x-h
    old_out=e-x
    outside_loss=e0-e
    old_loss=b-outside_loss
    assert 0<=b<=h<=k-x and 0<=e<=e0<=k
    assert 0<=outside_loss<=b and 0<=old_loss<=old_out<=u
    assert old_out-old_loss==e0-x-b
    return u,old_out,outside_loss,old_loss
def build():
    with (root/'observed/allocations.csv').open() as h:data=list(csv.DictReader(h))
    start={v['term']:int(v['flexible_entrants']) for v in data if v['booking_pct_of_k']=='0'}
    rows=[]
    for v in data:
        t=v['term'];e0=start[t]
        k,x,h,e,b=[int(v[q]) for q in ('k','original_exits','protected','flexible_entrants','missing_before_protection')]
        u,d,a,o=split(k,x,h,e0,e,b)
        rows.append(dict(term=t,booking_pct=v['booking_pct_of_k'],capacity=k,original_exits=x,held=h,
          eligible_unbooked=u,entrants_before=e0,entrants_after=e,omitted_unbooked=d,
          omitted_pct=round(100*d/u,1) if u else 'NA',restored=b,entrants_displaced=a,
          additional_unbooked_displaced=o,unbooked_out_before=d-o))
    return rows
def test():
    n=0
    for order in permutations(range(6)):
        for x in [0,1,2]:
            old=set(range(3-x))
            for size in range(len(old)+1):
                for c in combinations(old,size):
                    H=set(c);before=set(order[:3])
                    after=H|set([i for i in order if i not in H][:3-size])
                    assert split(3,x,size,len(before-old),len(after-old),len(H-before))==(
                        len(old-H),len(old-after),len((before-after)-old),len((before-after)&old))
                    n+=1
    print(n,'synthetic continuity checks passed')
if __name__=='__main__':
    test()
    rows=build()
    with (root/'continuity.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
