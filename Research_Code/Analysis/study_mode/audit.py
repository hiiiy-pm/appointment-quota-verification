from model import *
from policy import assess,rank
def transitions(y,pt,o,f,ref):
 n=len(y); v=assess(y,o,10,f)
 for key,x in v.items():require(x==ref[key],'Policy grid mismatch '+key)
 k,F,M=v['k'],v['offers'],v['M']
 L=set(o[0,:k]);H=set(o[0,:F]);out=[]
 for tag,r in zip(['LW','W'],o[1:]):
  raw=set(r[:k]); free=H|set([i for i in r if i not in H][:k-F])
  require(len(free-raw)==v['free_'+tag+'_lost'],'restoration')
  require(sum(y[list(free)])==v['L']+v['free_'+tag+'_gain'],'protected cases')
  pairs=[('update',L,raw),('protection',raw,free),('combined',L,free)]
  if M<=k-F:
   pool=L-H
   exact=H|set([i for i in r if i not in L][:M])|set([i for i in r if i in pool][:k-F-M])
   require(sum(y[list(exact)])==v['L']+v['equal_'+tag+'_gain'],'exact cases')
   pairs.append(('target',free,exact))
  for step,A,B in pairs:
   require(len(A)==len(B)==k,'capacity')
   if step in ('protection','target','combined'):require(H<=B,'booking')
   for mode,g in [('PT',1),('FT',0)]:
    G=set(np.flatnonzero(pt==g))
    before=len(G&A);after=len(G&B);added=len(G&(B-A));removed=len(G&(A-B))
    require(after-before==added-removed,'flow')
    out.append(dict(f=f,proposal=tag,step=step,mode=mode,n=len(G),before=before,after=after,added=added,removed=removed,net=added-removed))
   require(out[-1]['net']+out[-2]['net']==0,'balance')
 return out
def main(path):
 require(sys.version_info[:2]==(3,13) and __debug__,'Use Python 3.13')
 require([ver[k] for k in ('numpy','pandas','scipy','sklearn')]==['2.3.5','2.3.3','1.16.3','1.7.2'],'Install requirements.txt')
 inp=e.source(path)
 a,c=[e.read(y,inp[y]) for y in (2021,2022)]
 require(all(e.state[t+'_sha256']==v for t,v in json.loads((root/'hashes.json').read_text()).items()),'Wrong UPV version')
 e.prepare(a,c);del c
 require(e.state['leave_match'] and not e.state.get('conflicts') and not e.state['warnings'],'Cohort')
 grid=pd.read_csv(root/'grid.csv').query('q==10 and f in [5,7] and not omit_coverage').set_index(['pop','spec','cv','f'])
 bounds=pd.read_csv(root/'study_mode_bounds.csv').set_index(['population','fields','fold','proposal'])
 rows=[]
 for j,key in enumerate(itertools.product(['all','refit'],['T10','T26','V10','V26'],['S','G']),1):
  pop,spec,cv=key;print(j,'/16',key,flush=True)
  d=(a if pop=='all' else a[~a.leave]).sort_index()
  y,s=train(d,spec,cv,False);o=rank(s);pt=d.PT.to_numpy()
  for f in (5,7):
   result=transitions(y,pt,o,f,grid.loc[key+(f,)])
   for r in result:
    if f==5 and r['mode']=='PT' and r['step']=='protection':
     b=bounds.loc[key+(r['proposal'],)]
     require(b.raw_PT==r['before'] and b.protected_PT_lower<=r['after']<=b.protected_PT_upper,'bounds')
     require(sum(pt[o[0,:int(grid.loc[key+(f,),'k'])]])==b.original_PT,'initial count')
    rows.append(dict(pop=pop,spec=spec,fold=cv,**r))
 out=pd.DataFrame(rows)
 require(len(out)==384+4*int((grid.margin>=0).sum()),'row count')
 dest=root/'Study_Mode.zip'
 with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',compression=8) as z:
  z.writestr('flows.csv',out.to_csv(index=False))
  z.writestr('status.json',json.dumps(dict(complete=True,versions=ver,designs=16,rows=len(out))))
 dest.with_suffix('.tmp').replace(dest)
 print('Saved Study_Mode.zip',len(out),'rows')
if __name__=='__main__':main(Path(sys.argv[1]))
