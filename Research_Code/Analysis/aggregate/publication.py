"""Export component figures and tables."""
from pathlib import Path
import csv,shutil
base=Path(__file__).resolve().parents[1]
o=base/'output'
dest=o/'article'
dest.mkdir(exist_ok=True)
for n,i in [('2','1'),('3','3'),('S','2')]:
    for ext in ['png','pdf','svg','tif']:
        shutil.copy(o/f'figures/Figure_{i}.{ext}',dest/f'Figure_{n}.{ext}')
for n,i in [('2','2'),('3','3'),('S1','1'),('S2_extra','4')]:
    name={'S1':'Entrant_counts','S2_extra':'Switch_counts'}.get(n,'Table_'+n)
    shutil.copy(o/f'tables/Table_{i}.csv',dest/(name+'.csv'))
shutil.copy(base/'workflow.csv',dest/'Table_1.csv')
with open(o/'tables/Table_X1.csv') as f, open(dest/'Register_sensitivity.csv','w',newline='') as h:
    w=csv.writer(h)
    w.writerow(['Cohort','Design','Entry difference 5','Entry difference 7','Guaranteed exchanges 5','Guaranteed exchanges 7'])
    for r in csv.DictReader(f):
        m=int(r['M'])
        a,b=m-int(r['New 5']),m-int(r['New 7'])
        if a<0<b and m<=int(r['Open 7']):
            w.writerow([r['Cohort'],r['Design'],a,b,-a-1,b-1])
