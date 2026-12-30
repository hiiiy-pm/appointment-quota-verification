"""OULAD external check. The digital blocks are VLE clicks and submissions."""
from engine import np,pd,require,Path,zipfile,io
from contextlib import contextmanager
from transfer import fit
K=['code_module','code_presentation','id_student']
@contextmanager
def source(p,name):
    name=name.lower()+'.csv'
    if p.is_dir():
        candidates=[f for f in p.rglob('*.csv') if f.name.lower()==name and '__MACOSX' not in f.parts]
        if candidates:
            require(len(candidates)==1,'duplicates')
            with candidates[0].open('rb') as h:yield h
            return
    zips=[p] if p.is_file() else list(p.rglob('*.zip'))
    found=[]
    for f in zips:
        if zipfile.is_zipfile(f):
            with zipfile.ZipFile(f) as z:
                for item in z.namelist():
                    if '__MACOSX' not in item and Path(item).name.lower()==name:found.append((f,item))
    require(len(found)==1,'missing_or_repeated')
    with zipfile.ZipFile(found[0][0]) as z,z.open(found[0][1]) as h:yield h

def features(path):
    def read(name,cols):
        with source(path,name) as f:return pd.read_csv(f,usecols=cols)
    d=read('studentInfo',K+['studied_credits','num_of_prev_attempts','final_result']).merge(
          read('studentRegistration',K+['date_registration','date_unregistration']),on=K,validate='1:1')
    for column in ('date_registration','date_unregistration'):
        d[column]=pd.to_numeric(d[column],errors='coerce')
    d=d[d.date_registration.le(41)&(d.date_unregistration.isna()|d.date_unregistration.gt(41))].copy()
    require(d.final_result.isin(['Withdrawn','Pass','Fail','Distinction']).all(),'outcome')
    d['event']=d.final_result.eq('Withdrawn').astype(int)
    with source(path,'studentVle') as f:
        pieces=[]
        for part in pd.read_csv(f,usecols=K+['date','sum_click'],chunksize=400000):
            a=part[part.date.between(0,41)]
            pieces.append(a.groupby(K+['date']).sum_click.sum())
    act=pd.concat(pieces).groupby(level=[0,1,2,3]).sum().reset_index()
    act=act[act.sum_click>0].copy();act['late_clicks']=act.sum_click.where(act.date>=21,0)
    v=act.groupby(K).agg(clicks=('sum_click','sum'),days=('date','size'),late=('late_clicks','sum'),last=('date','max'))
    a=read('assessments',K[:2]+['id_assessment','assessment_type'])
    b=read('studentAssessment',['id_student','id_assessment','date_submitted','is_banked'])
    q=b[b.is_banked.eq(0)&b.date_submitted.between(0,41)].merge(a,on='id_assessment',validate='m:1')
    q=q[q.assessment_type!='Exam'].copy();q['late_sub']=q.date_submitted.ge(21).astype(int)
    m=q.groupby(K).agg(sub=('date_submitted','size'),recent=('late_sub','sum'),last_sub=('date_submitted','max'))
    d=d.join(v,on=K).join(m,on=K)
    d[['last','last_sub']]=d[['last','last_sub']].fillna(-1)
    d[list(v)+list(m)]=d[list(v)+list(m)].fillna(0)
    return d
def run(path,report):
    d=features(path);rows=[]
    for term in ['B','J']:
        a=d[d.code_presentation=='2013'+term]
        b=d[d.code_presentation=='2014'+term]
        common=sorted(set(a.code_module)&set(b.code_module))
        require(len(common)>0,'modules')
        def one(x):
            return x[x.code_module.isin(common)].sort_values(['id_student','code_module']).drop_duplicates('id_student').set_index('id_student')
        a=one(a);b=one(b);b=b[~b.index.isin(a.index)]
        require(len(b)>=200 and b.event.nunique()==a.event.nunique()==2,'cohort')
        base=['studied_credits','num_of_prev_attempts','date_registration']
        for i,module in enumerate(common):
            name='module'+str(i)
            a[name]=a.code_module.eq(module).astype(int);b[name]=b.code_module.eq(module).astype(int)
            base.append(name)
        v=['clicks','days','late','last'];s=['sub','recent','last_sub']
        P=[fit(a[base+cols],a.event.to_numpy(),b[base+cols]) for cols in [v,v+s,s]]
        rows.append(dict(term=term,modules=len(common),train_n=len(a),train_events=int(a.event.sum()),**report(P,b.event.to_numpy())))
    return rows
