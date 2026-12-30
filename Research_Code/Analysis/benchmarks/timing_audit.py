"""Five-series stability screen and order-balanced component checks."""
from pathlib import Path
import pandas as pd,numpy as np, csv,sys
def read(f):return pd.read_csv(f,float_precision='round_trip')
a=Path('.')
w4=a/'performance/windows_4'
series=[a]+[a/'performance'/('windows_'+str(j)) for j in range(1,4)]+[w4]
labels=['Linux','W1','W2','W3','W4']
ranks={}
cases={10000:('Fill','Scan'),50000:('Fill','Scan'),4:('batch','full'),32:('batch','repeat')}
def summary(z,col):
    return z.groupby(['seed','method'])[col].median().unstack()
def diff(z,n,col):
    t=summary(z,col)
    x,y=[t[j].to_numpy() for j in cases[n]]
    assert len(x)==(10 if n<100 else 20)
    r=np.random.default_rng(891715).integers(0,len(x),size=(20000,len(x)))
    lo,hi=1000*np.percentile(np.median(y[r],axis=1)-np.median(x[r],axis=1),[2.5,97.5])
    return [np.median(x),np.median(y),1000*(np.median(y)-np.median(x)),lo,hi,int(sum(x<y)),int(sum(x>y))]
def add(s,n,d):
    x=d.copy()
    x['neutral']=x['work']+x.groupby(['seed','rep'])['common'].transform('mean')
    row=[s,n,*cases[n],*diff(x,n,'total'),100*np.median(x['common']/x.total),diff(x,n,'neutral')[2],diff(x,n,'work')[2]]
    return row
rows=[]
for label,where in zip(labels,series):
    x=read(where/'sessions.csv');y=read(where/'batch_timings.csv')
    ids=x.iloc[:,:4],y.iloc[:,:-2]
    if label=='Linux':orig=ids
    else:assert all(u.equals(v) for u,v in zip(ids,orig))
    x=x[x.rep!='memory'].copy()
    assert len(x)==1080 and len(y)==810
    for n,g in x.groupby('n'):
        for col in ['ms1','ms10','ms25','ms50','ms100','ms250','ms500','ms1000']:
            r=summary(g,col).median().sort_values()
            ranks.setdefault((n,col),{})[label]=r.index[0]
    for (n,c),g in y.groupby(['p','mode']):
        r=summary(g,'total_ms').median().sort_values()
        ranks.setdefault((n,c),{})[label]=r.index[0]
    for n,pair in cases.items():
        if n>100:
            z=x[(x.n==n)&x.method.isin(pair)].copy()
            z['total']=z.ms1;z['common']=z.setup_ms+z.validation_ms
        else:
            z=y[(y.p==n)&y.method.isin(pair)&(y['mode']==('near' if n==4 else 'one'))].copy()
            z['total']=z.total_ms;z['common']=z.setup_ms
        z['work']=z.total-z['common']
        rows.append(add(label,n,z))
assert len(ranks)==33
q=pd.DataFrame.from_dict(ranks,orient='index')[labels]
q['variable']=q.nunique(axis=1)>1
q.to_csv('output/minima.csv',index_label=['n','task'])
def output(file,t):
    cols='series n A B A_ms B_ms gap_us low high wins_A wins_B common_pct equalized_us work_us'.split()
    if len(t[0])>14:
        cols+='isolated_us isolated_low isolated_high AB_us BA_us saved fewest most ops_A ops_B'.split()
    f=pd.DataFrame(t,columns=cols)
    f.to_csv('output/'+file+'.csv',index=False)
    return f
df=output('component_gaps',rows)
data=pd.concat([read('performance/block%d.csv'%j) for j in [1,2,3]])
assert len(data)==7200 and (data.groupby(['block','n','seed','place','method']).size()==10).all()
data['rep']=data.block*100+data.pair
new=[]
for n,(A,B) in cases.items():
    g=data[data.n==n].copy()
    g['AB']=(g.method==A)==(g.place==1)
    for k in range(4):
        z=g if k==0 else g[g.block==k]
        r=add('all' if not k else str(k),n,z)
        v=diff(z,n,'isolated')
        new.append(r+v[2:5]+[diff(z[z.AB==p],n,'total')[2] for p in [True,False]]+[z.saved.median(),z.saved.min(),z.saved.max(),z.opsA.median(),z.opsB.median()])
blocks=output('order_balance',new)
records=[]
for label,base in zip(['Linux','W1','W2','W3','W4'],[a]+[a/'performance'/('windows_'+str(j)) for j in range(1,4)]+[a/'performance/windows_4']):
    read=lambda f:pd.read_csv(base/f,float_precision='round_trip')
    x=read('sessions.csv')
    y=read('batch_timings.csv')
    def run(n,mode,g,metric):
        z=g.groupby(['seed','method'])[metric].median().unstack()
        j=np.random.default_rng(891715).integers(0,len(z),size=(20000,len(z)))
        v=z.median().sort_values()
        boot={c:np.median(z[c].to_numpy()[j],axis=1) for c in v.index}
        first=v.index[0]
        for c in v.index[1:]:
            lo,hi=np.percentile((boot[c]-boot[first])*1000,[2.5,97.5])
            records.append([label,n,mode,first,c,1000*(v[c]-v[first]),lo,hi,lo>0])
    for n,g in x[x.rep!='memory'].groupby('n'):
        for mode in [1,10,25,50,100,250,500,1000]:
            run(n,str(mode),g,'ms'+str(mode))
    for (n,mode),g in y.groupby(['p','mode']):run(n,mode,g,'total_ms')
t=pd.DataFrame(records,columns=['series','n','task','minimum','other','gap_us','lo','hi','above'])
r=[]
for (n,mode),g in t.groupby(['n','task']):
    fixed=g.minimum.nunique()==1
    r.append([n,mode,g.minimum.iloc[0] if fixed else 'varies',g.groupby('series').above.all().sum(),
              'shift' if not fixed else 'clear' if g.above.all() else 'close'])
classes=pd.DataFrame(r,columns=['n','task','method','positive_series','screen'])
classes.to_csv('output/stability.csv',index=False)
t.to_csv('output/all_contrasts.csv',index=False)
assert len(t)==690 and len(classes)==33
def table(name,lines):
    Path('output/'+name+'.tex').write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in lines)+r'\bottomrule'+'\n',encoding='utf8')
grid=[]
for row in sorted(classes.itertuples(),key=lambda v:(v.n,int(v.task) if v.task.isdigit() else v.task)):
    z=t[(t.n==row.n)&(t.task==row.task)]
    wins=[z[z.series==s].minimum.iloc[0].title() for s in labels]
    grid.append([row.n,row.task,*wins,row.positive_series,row.screen])
table('minimum_grid',grid)
def interval(lo,hi):return f'[{lo:.1f}, {hi:.1f}]'
names={10000:'10k',50000:'50k',4:'Near',32:'One'}
table('ordering',[[names[x.n],x.series,f'{x.gap_us:+.2f}',interval(x.low,x.high),
       f'{x.isolated_us:+.2f}',interval(x.isolated_low,x.isolated_high),f'{x.AB_us:+.1f}',f'{x.BA_us:+.1f}']
       for x in blocks.itertuples()])
table('components',[[names[x.n],x.A.title(),x.B.title(),f'{x.common_pct:.1f}',f'{x.gap_us:+.2f}',interval(x.low,x.high),
          f'{x.equalized_us:+.2f}',f'{x.work_us:+.2f}'] for x in df.itertuples() if x.series=='W4'])
print(classes.screen.value_counts())
