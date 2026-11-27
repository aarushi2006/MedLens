from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
P=Path(__file__).resolve().parent/'results'
d=pd.read_csv(P/'comparison.csv'); names=['Postoperative AKI','AKI progression (14d)','Dialysis (14d)','Mortality (14d)','Composite (14d)','CRRT mortality (28d)','CRRT mortality (90d)']
fig,ax=plt.subplots(figsize=(9,5)); bars=ax.barh(names,d.roc_auc,color=['#2563eb']+['#64748b']*4+['#0d9488']*2); ax.invert_yaxis(); ax.set_xlim(0,1); ax.axvline(.5,color='gray',linestyle='--'); ax.bar_label(bars,fmt='%.3f',padding=3); ax.set_xlabel('Test ROC-AUC (not accuracy)'); ax.set_title('MedLens | Logistic Regression across seven outcomes'); fig.tight_layout(); fig.savefig(P/'roc_auc.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5));
for row,name in zip(d.itertuples(),names):
    q=pd.read_csv(P/f'{row.target}_predictions.csv'); precision,recall,_=precision_recall_curve(q.actual,q.score); ax.plot(recall,precision,label=f'{name} (AP {row.average_precision:.3f})')
ax.set(xlabel='Recall',ylabel='Precision',title='Precision–recall curves on separate test cohorts',xlim=(0,1),ylim=(0,1.03)); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(P/'precision_recall.png',dpi=160); plt.close(fig)
