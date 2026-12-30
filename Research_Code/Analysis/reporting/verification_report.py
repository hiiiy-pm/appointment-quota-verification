"""Assemble the eight article tables and six figures from the component results."""
from decimal import Decimal, ROUND_HALF_UP
import shutil
import pandas as pd
import numpy as np
from decision_figures import plt, navy, blue, grey, amber, save, OUT
from verify_order import masses

joint = OUT/'joint'
article = OUT/'article'
base = OUT/'components'


def fmt(x, n=2):
    return str(Decimal(str(round(x,10))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def rows(key, data):
    (OUT/(key+'.tex')).write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in data),encoding='utf8')


def risk_tables():
    data = pd.read_csv(joint/'risk.csv')
    bnd = pd.read_csv(joint/'bounds.csv')
    w, q, sweep = [], [], []
    for r in data.itertuples():
        p = masses(r.higher_new,r.group,r.new,r.take,r.target)
        assert np.allclose([float(x) for x in p],[r.p_expand,r.p_tie,r.p_restrict],rtol=1e-12,atol=0)
    for (term,dec),z in data.groupby(['term','decimals'],sort=False):
        g = z.set_index('status')
        a,l,u = [g.loc[tag] for tag in ('recorded','drop_new','drop_old')]
        for b in bnd.query('term==@term and decimals==@dec').itertuples():
            assert (b.low,b.high)==((l.low,u.high) if b.reorder else (l.kept_order,u.kept_order))
        if dec in (-1,3,2):
            for key,r in g.iterrows():
                w.append([term,'Full' if dec<0 else dec,key.replace('drop_',''),int(r.higher_new),
                          int(r.group),int(r.new),int(r['take']),int(r.low),int(r.high),int(r.kept_order)])
            if term=='J':
                q.append(['Full' if dec<0 else dec,int(a.low),int(a.high),int(l.kept_order),int(u.kept_order),
                          int(l.low),int(u.high),l.p_expand,l.p_restrict])
        if term=='J' and dec==2:
            for m in range(70,198):
                def prob(r):
                    return masses(int(r.higher_new),int(r.group),int(r.new),int(r['take']),m)
                lo,hi = prob(l),prob(u)
                assert lo[0]>=hi[0] and lo[2]<=hi[2]
                sweep.append([m,*map(float,[hi[0],lo[0],lo[2],hi[2]])])
    rows('boundary_groups',w)
    pd.DataFrame(q,columns='precision recorded_lo recorded_hi fixed_lo fixed_hi joint_lo joint_hi max_expand min_restrict'.split()).to_csv(article/'Table_6.csv',index=False)
    rows('risk_rows',[[a,f'{b}--{c}' if b!=c else b,f'{d}--{e}',f'{f}--{g}',fmt(100*h,5),fmt(100*i,5)]
                       for a,b,c,d,e,f,g,h,i in q])
    e = pd.DataFrame(sweep,columns='quota min_expand max_expand min_restrict max_restrict'.split())
    e.to_csv(OUT/'envelopes.csv',index=False)
    fig,(a,b)=plt.subplots(1,2,figsize=(7.55,2.65),gridspec_kw={'width_ratios':[1.23,1],'wspace':.47})
    a.fill_between(e.quota,e.min_expand,e.max_expand,step='post',color='#DCEDEA')
    for key,color,ls in [('max_expand',blue,'-'),('min_expand',navy,'--')]:
        a.step(e.quota,e[key],where='post',color=color,lw=1.65,ls=ls)
    a.set(xlim=(130,181),ylim=(-.045,1.05),xticks=[132,144,156,168,180],
          yticks=[0,.25,.5,.75,1],ylabel='Expansion probability',xlabel='Exact quota')
    a.set_title('A   Bounds across exit sets',loc='left')
    a.text(153,.67,'Upper bound',ha='center',color=blue,weight='bold')
    a.text(153,.26,'Lower bound',ha='center',color=navy,weight='bold')
    a.scatter([150,150],[0,1],s=22,color=amber,zorder=5)
    a.text(150,.45,'150',ha='center',color=amber,weight='bold')
    zoom=e[e.quota.between(133,143)]
    b.semilogy(zoom.quota,zoom.max_expand,marker='o',color=blue,ms=3.8)
    b.set(xticks=[133,135,137,139,141,143],xlabel='Exact quota',ylim=(1e-10,2),yticks=[1e-10,1e-8,1e-6,1e-4,1e-2,1])
    b.set_title('B   Upper bound near 137',loc='left')
    b.set_ylabel('Expansion probability')
    val=e.loc[e.quota==137,'max_expand'].item()
    b.scatter(137,val,s=34,color=amber,zorder=5)
    b.annotate(f'{100*val:.5f}%',(137,val),xytext=(138,1.6e-7),weight='bold',color=amber,
               arrowprops=dict(arrowstyle='-',color=amber))
    for ax in (a,b):
        ax.grid(axis='y',alpha=.23)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.6,length=2)
    save(fig,'risk_curve')
    print(e.query('quota in [137,150]'))


def costs():
    df = pd.read_csv(joint/'checks.csv')
    cols = ['term','design','trial','offset']
    p = df.pivot(index=cols,columns='policy',values='checks')
    assert p.shape==(3200,3) and p.notna().all().all()
    other = pd.read_csv(joint/'orders.csv')
    assert len(other)==64000 and not other.duplicated(cols+['repeat']).any()
    orig = pd.read_csv(joint/'mask.csv')
    orig['offset'] = orig.target_type.replace({'local':'0'})
    key = cols+['policy']
    expected = df.query('offset in ["fixed","0"] and policy!="screen"')
    assert orig.set_index(key).checks.sort_index().equals(expected.set_index(key).checks.sort_index())
    a,b,c = [],[],[]
    for label in ['fixed','-5','-3','-1','0','1','3','5']:
        row = p.xs(label,level='offset')
        delta = row.screen-row.priority
        rep = other.query('offset==@label').groupby('repeat')[['random','screen']].mean()
        assert len(row)==400 and len(rep)==20
        tag = 'Fixed' if label=='fixed' else '$'+format(int(label),'+d')+'$' if label!='0' else '$0$'
        a.append([label,row.random.mean(),row.screen.mean(),row.priority.mean(),delta.mean(),
                  rep.random.mean(),rep.screen.mean()])
        b.append([tag,*[fmt(x) for x in a[-1][1:]]])
        c.append([tag,(delta>0).sum(),(delta==0).sum(),(delta<0).sum(),
                  fmt(rep.random.min(),4),fmt(rep.random.max(),4),fmt(rep.screen.min(),4),
                  fmt(rep.screen.max(),4),(rep.screen>row.priority.mean()).sum()])
    pd.DataFrame(a,columns='offset random screened priority saving mean_random20 mean_screened20'.split()).to_csv(OUT/'order_means.csv',index=False)
    rows('order_means',b)
    rows('repeat_rows',c)
    cells = []
    for (term,design),group in p.xs('0',level='offset').groupby(level=['term','design']):
        d = group.screen-group.priority
        cells.append([term,design,fmt(group.random.mean()),fmt(group.screen.mean()),fmt(group.priority.mean()),
                      (d>0).sum(),(d==0).sum(),(d<0).sum()])
    rows('design_rows',cells)
    f = pd.read_csv(OUT/'field/corners.csv').query('scenario=="record"')
    totals = pd.read_csv(OUT/'field/directions.csv')
    errors = strict = 0
    for r in f.dropna().itertuples():
        for t in range(r.lower,r.upper+1):
            x,y = t-r.entrants,t-r.target+r.naive
            errors += int(np.sign(x)!=np.sign(y))
            strict += int(x*y<0)
    assert totals.loc[totals.pct==100,'wrong'].sum()==0
    assert (errors,strict)==(totals.wrong.sum(),35)
    print('Three-way errors, strict errors',errors,strict)


def assemble():
    article.rename(base)
    article.mkdir()
    for path in base.iterdir():
        if not path.name.startswith(('Figure_','Table_')) or path.name.startswith('Figure_S.'):
            shutil.copyfile(path,article/path.name)
    for old,new in [(4,2),(5,3),(6,4),(7,5),(3,8)]:
        shutil.copyfile(base/f'Table_{old}.csv',article/f'Table_{new}.csv')
    t = pd.read_csv(base/'Table_8.csv')
    t[t.Series=='Initial'].to_csv(article/'Table_1.csv',index=False,float_format='%.3f')
    risk_tables()
    costs()
    for ext in ['pdf','svg']:
        for old,new in [(5,1),(1,2),(4,3),(6,4)]:
            shutil.copyfile(base/f'Figure_{old}.{ext}',article/f'Figure_{new}.{ext}')
        shutil.copyfile(OUT/f'risk_curve.{ext}',article/f'Figure_5.{ext}')


if __name__=='__main__':
    assemble()
