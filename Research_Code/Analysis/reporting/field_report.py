"""Recompute the module comparison and audit the recorded aggregate paths."""
from pathlib import Path
import csv
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42, 'svg.fonttype':'none', 'font.family':'DejaVu Sans'})
from disjoint_pools import combine

D=Path(__file__).resolve().parent
out=D/'output'
folder=out/'ranks' if (out/'ranks').is_dir() else D/'evidence'
def read(name,where=folder):
    with (where/(name+'.csv')).open(encoding='utf-8-sig') as h:
        return list(csv.DictReader(h))

def tex(name,rows):
    (out/(name+'.tex')).write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows)+('' if name.startswith('article/') else r'\bottomrule'+'\n'),encoding='utf8')

def pretty(x):
    return r'$\infty$' if str(x)=='inf' else str(x)
def main():
    profiles=read('local_costs')
    modules=read('modules')
    targets=read('module_targets')
    paths=read('paths')
    section=[]
    for season,month in zip('BJ',['February','October']):
        sub=[r for r in modules if r['term']==season]
        rows=[]
        for r in sub:
            costs={int(z['target']):float(z['cost']) for z in profiles if z['module']==r['module'] and z['term']==season}
            assert costs[int(r['current'])]==0
            assert [q for q in costs if costs[q]!=math.inf]==list(range(int(r['rmin']),int(r['rmax'])+1))
            rows.append(costs)
        table=combine(rows)
        for layout in ('separate','pooled'):
            subset=[r for r in targets if r['term']==season and r['layout']==layout]
            row=subset[0]
            assert sum(int(r['capacity']) for r in sub)==int(row['k'])
            at={int(r['target']):r['cost'] for r in subset}
            for r in subset:
                q=int(r['target'])
                assert r['cost']==r['integer_cost']
                if layout=='separate':
                    assert table[q]==float(r['cost'])
                path=[s for s in paths if s['term']==season and s['layout']==layout and int(s['target'])==q]
                if r['status']=='reachable':
                    assert len(path)==int(r['cost'])+1 and int(path[-1]['entry'])==q and path[0]['entry']==r['E']
                    assert all(abs(int(x['entry'])-int(y['entry']))<=1 for x,y in zip(path,path[1:]))
                else:
                    assert not path and r['cost']=='inf'
            m=int(row['M'])
            section.append([month,layout,row['E'],row['FeasibleMin']+'--'+row['FeasibleMax'],
                            row['ReachMin']+'--'+row['ReachMax'],*[pretty(at[q]) for q in (min(at),m-1,m,m+1,max(at))]])
    assert len(targets)==20
    tex('module_results',section)
    tex('module_rows',[[r[k] for k in ('term','module','day20','day41','capacity','originals','core','movable','current','rmin','rmax')] for r in modules])
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.85))
    for axis,term,month,letter in zip(axes,'BJ',['February','October'],'AB'):
        m=int(next(r['M'] for r in targets if r['term']==term))
        for name,ink,label,ls in [('pooled','#ae4c23','Pooled','--'),('separate','#006a70','Separate','-')]:
            seg=[r for r in paths if r['term']==term and r['layout']==name and int(r['target'])==m-1]
            steps=[int(r['step']) for r in seg]
            counts=[int(r['entry']) for r in seg]
            axis.step(steps,counts,where='post',color=ink,linestyle=ls,lw=2.5 if name=='pooled' else 1.35,label=label)
            axis.scatter(steps[-1],counts[-1],color=ink,s=22,zorder=4)
        axis.axhline(m,lw=.85,c='#6d7782',ls=':',zorder=1,label='Exact quota')
        axis.set_title(letter+'   '+month+'   ($M='+str(m)+'$)',fontweight='bold',fontsize=10,loc='left')
        axis.set_xlabel('Swaps completed',fontsize=9)
        axis.tick_params(labelsize=8)
        axis.set_xticks(range(0,7) if term=='B' else [0,5,10,15,20,25])
        axis.grid(axis='y',color='#dce5e9',linewidth=.45)
        axis.spines[['top','right']].set_visible(False)
        axis.set_ylim(bottom=m-2)
    axes[0].set_ylabel('Newcomers admitted by rank',fontsize=8.5)
    fig.subplots_adjust(left=.09,right=.985,bottom=.28,top=.87,wspace=.22)
    fig.legend(*axes[1].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=8.5)
    for ext in ('pdf','svg'):
        fig.savefig(out/('module_path.'+ext))
    plt.close(fig)
    sweep=read('target_sweep',out)
    show=[]
    for r in sweep:
        m=int(r['M'])
        if (r['rule']=='uniform' and (int(r['change']) in (-1,0,1) or (r['intake'],m) in [('B',64),('B',65),('J',132),('J',133)])) or (r['rule']!='uniform' and int(r['change'])==0):
            show.append([r['intake'],{'uniform':'Equal','active_x2':'Active','inactive_x2':'Inactive'}[r['rule']],
                        m,*[f'{100*float(r[c]):.2f}' for c in ('expand','tie','restrict')],
                        r['expand_median'],r['restrict_median']])
    tex('scenario_rows',show)
    print('Module queries',len(targets),'reachable',sum(r['status']=='reachable' for r in targets),
          'replayed swaps',sum(int(r['step'])>0 for r in paths))
if __name__=='__main__':main()

