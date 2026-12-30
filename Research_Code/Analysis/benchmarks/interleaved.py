"""Randomised wall-clock budgets and balanced short requests on matched instances."""
from pathlib import Path
import sys,csv,subprocess,random,json,hashlib,time,re
HERE=Path(__file__).resolve().parent
def rd(f):
 with f.open(encoding='utf-8-sig',newline='') as z:return list(csv.DictReader(z))
def solve(p,n,i,b):
 import scale as s
 from controlled_runs import current
 pools,e,q=s.case(p,n,i)
 truth,=[int(r['cost']) for r in rd(HERE/'scale.csv') if (int(r['p']),int(r['n']),int(r['seed']),r['method'])==(p,n,i,'DP')]
 off,pos,model=s.build_model(pools,q)
 opts={'mip_rel_gap':0.0,'disp':True}
 if b:opts['time_limit']=b
 c0=current();cpu=time.process_time();t=time.perf_counter()
 sol=s.milp(**model,options=opts)
 sec=time.perf_counter()-t;used=time.process_time()-cpu;c1=current()
 assert sol.status in (0,1)
 cost=bound=None
 if sol.x is not None:
  cost=off+round(sol.fun)
  steps=s.convert(pools,pos,sol.x);history=s.replay(pools,steps)
  bound=off+float(sol.mip_dual_bound)
  assert len(steps)==cost>=truth and bound<=truth+1e-5 and (history[0],history[-1])==(e,q)
 if sol.status==0:assert cost==truth and abs(cost-bound)<1e-5
 if not b:assert sol.status==0
 print('RESULT '+json.dumps([p,n,i,b,e,q,truth,sol.status,cost,bound,sec,used,c0,c1,hashlib.sha256(json.dumps(pools).encode()).hexdigest()]))
def pair(block):
 import balanced as m
 design=[(n,i) for n in [1000,10000,50000,4,16] for i in range(20 if n>=1000 else 10)]
 random.Random(81008+block).shuffle(design)
 with open(f'paired{block}.csv','x',newline='') as f:
  g=csv.writer(f);g.writerow('block size seed pair place method total common work prepared saved opsA opsB'.split())
  for n,i in design:
   names,bench,solve,ref,saved,oa,ob=m.single(n,i) if n>=1000 else m.group(n,i,single_target=n==16)
   for k in names:bench(k);assert solve(k)==ref
   for j,flip in enumerate(m.pairs(block,n*100+i)):
    order=names[::-1] if flip else names
    times=[bench(k) for k in order]
    for place,k in enumerate(order,1):
     reps=40 if n<100 else 6
     t=time.perf_counter_ns()
     for _ in range(reps):answer=solve(k)
     v=(time.perf_counter_ns()-t)/reps/1e6
     assert answer==ref
     g.writerow([block,n,i,j,place,k,*times[place-1],v,saved,oa,ob])
   f.flush()
def run():
 plan=[(p,n,i,b) for p,n in [(8,1000),(32,400)] for i in range(5) for b in (5,12,0)]
 random.Random(233718).shuffle(plan)
 Path('plan.json').write_text(json.dumps(dict(budgets=plan,balanced=[31,32,33],tasks=[1000,10000,50000,4,16])))
 Path('traces').mkdir(exist_ok=True)
 with open('experiment.csv','x',newline='') as f:
  out=csv.writer(f);out.writerow('p n seed limit start target oracle status cost dual wall cpu coreStart coreEnd fingerprint iterations nodes'.split())
  for j,case in enumerate(plan):
   path=Path('traces')/('ip_'+'_'.join(map(str,case))+'.log')
   with path.open('wb') as stream:subprocess.run([sys.executable,'-B','-u',__file__,'solver',*map(str,case)],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=240)
   log=path.read_text()
   row=json.loads(next(x[7:] for x in log.splitlines() if x.startswith('RESULT ')))
   fields=[re.findall(r'(?m)^ +'+name+r' +(\d+)',log) for name in ('LP iterations','Nodes')]
   out.writerow(row+[h[-1] if h else '' for h in fields]);f.flush()
   print(j,case,row[7:9],round(row[10],2),flush=True)
 for block in [31,32,33]:
  subprocess.run([sys.executable,'-B','-u',__file__,'pair',str(block)],check=True)
  print(block,'ok',flush=True)
if __name__=='__main__':
 if len(sys.argv)==1:run()
 elif sys.argv[1]=='pair':pair(int(sys.argv[2]))
 else:solve(*map(int,sys.argv[2:]))
