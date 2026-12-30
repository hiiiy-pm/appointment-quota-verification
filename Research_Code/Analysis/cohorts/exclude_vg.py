import csv
from collections import Counter
rows=[r for r in csv.DictReader(open('secondary/common.csv')) if r['site']=='UPV']
kept=[r for r in rows if not(r['design'].startswith('V') and r['fold']=='G')]
assert len(rows)==32 and len(kept)==24
with open('sensitivity_vg.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['subset','share','comparisons','opposite','both_expand','both_restrict','other'])
 for label,group in [('all',rows),('exclude_VG',kept)]:
  for t in range(5,36,5):
   z=Counter(r['result_'+str(t)] for r in group)
   a=[z[x] for x in ['opposite','both_expand','both_restrict']]
   w.writerow([label,t,len(group),*a,len(group)-sum(a)])
