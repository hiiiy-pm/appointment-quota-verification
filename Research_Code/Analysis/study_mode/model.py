"""Targeted UPV policy audit. All row-level data stay in memory."""
from pathlib import Path
import sys,json,hashlib,zipfile,platform,os,time,itertools
import engine as e
from engine import np,pd,require
from sklearn.model_selection import GroupKFold,StratifiedGroupKFold
from policy import rank,assess,bootstrap,metrics
import scipy
root=Path(__file__).resolve().parent
dst=root/'data'
B=2000
ver=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=e.sklearn.__version__,scipy=scipy.__version__)
def train(d,spec,cv,omit):
    y=d.event.to_numpy(dtype=np.int64);g=d.index.to_numpy()
    folds=list((GroupKFold if cv=='G' else StratifiedGroupKFold)(5).split(d,y,g))
    fields=(e.core if spec[0]=='T' else e.core[2:]+e.flags)+(e.load if spec.endswith('26') else [])
    L=[x for x in d if x.startswith('l_') and not (omit and x.endswith('_coverage'))]
    W=[x for x in d if x.startswith('w_')]
    require(len(L)==(40 if omit else 48) and len(W)==5 and len(fields)==int(spec[1:]),'fields')
    return y,np.stack([e.predict(d[fields+block],y,g,folds) for block in [L,L+W,W]])

