import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('run'); a=p.parse_args(); root=Path(a.run)
m=json.loads((root/'metrics.json').read_text()); folds=m['folds']
fig,ax=plt.subplots(); ax.plot([r['fold'] for r in folds],[r['train']['macro_f1'] for r in folds],marker='o',label='Train'); ax.plot([r['fold'] for r in folds],[r['heldout']['macro_f1'] for r in folds],marker='o',label='Outer held-out'); ax.set(xlabel='Fold',ylabel='Macro-F1',ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(root/'fold_f1.png',dpi=160); plt.close(fig)
d=pd.read_csv(root/'selective.csv'); fig,ax=plt.subplots()
for name,g in d.groupby('probability'):
    g=g.dropna(subset=['retained_error']).sort_values('coverage'); ax.plot(g.coverage,g.retained_error,marker='o',label=name)
ax.set(xlabel='Coverage',ylabel='Retained error',xlim=(0,1),ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(root/'risk_coverage.png',dpi=160); plt.close(fig)
