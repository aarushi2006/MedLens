"""Three independent clinical modules, all using Logistic Regression only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, brier_score_loss, roc_curve)
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; RESULTS=ROOT/'results'; MODELS=ROOT/'models'

def vital_cohort():
    d=pd.read_csv(DATA/'clinical_data.csv')
    d['age']=pd.to_numeric(d.age.replace('>89',90),errors='coerce')
    l=pd.read_csv(DATA/'lab_data.csv',usecols=['caseid','dt','name','result'])
    l  =l[l.name.eq('cr')].merge(d[['caseid','opend','preop_cr']],on='caseid')
    l['result']=pd.to_numeric(l.result,errors='coerce')
    l=l[(l.result>0)&(l.dt>l.opend)&(l.dt<=l.opend+7*86400)]
    l['event']=((l.dt<=l.opend+2*86400)&(l.result-l.preop_cr>=.3-1e-8))|(l.result>=1.5*l.preop_cr)
    y=l.groupby('caseid').event.max()
    d=d[d.caseid.isin(y.index)&d.preop_cr.gt(0)&d.age.ge(18)&d.subjectid.notna()].copy()
    d['postoperative_aki']=d.caseid.map(y).astype(int)
    return d.reset_index(drop=True)

def pipeline(features,categorical,weighted):
    numeric=[c for c in features if c not in categorical]
    pre=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median'))
                                                ,('scale',StandardScaler())]),numeric),('category',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),categorical)])
    return Pipeline([('preprocess',pre),('classifier',LogisticRegression(C=1.0,class_weight='balanced' if weighted else None,max_iter=2000,random_state=42))])

def threshold(y,p):
    precision,recall,t=precision_recall_curve(y,p)
    f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(t[np.argmax(f)])

def train_one(stage,target,train,test,features,cats,cv=None,validation=None):
    x=train[features]; y=train[target].astype(int); xt=test[features]; yt=test[target].astype(int)
    candidates=[]
    for weighted in (False,True):
        model=pipeline(features,cats,weighted)
        if validation is None:
            yp=y; p=cross_val_predict(model,x,y,cv=cv,method='predict_proba')[:,1]
        else:
            model.fit(x,y); yp=validation[target].astype(int); p=model.predict_proba(validation[features])[:,1]
        ap=average_precision_score(yp,p); auc=roc_auc_score(yp,p)
        candidates.append((ap,weighted,threshold(yp,p),auc,model))
        candidate_rows.append(dict(stage=stage,target=target,weighted=weighted,selection_ap=ap,selection_auc=auc))
    ap,weighted,t,auc,model=max(candidates,key=lambda a:a[0]); model.fit(x,y)
    p=model.predict_proba(xt)[:,1]; pred=p>=t; tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
    row=dict(stage=stage,target=target,model='Weighted Logistic Regression' if weighted else 'Logistic Regression',features=len(features),train=len(train),test=len(test),test_positive=int(yt.sum()),threshold=t,selection_ap=ap,selection_auc=auc,roc_auc=roc_auc_score(yt,p),average_precision=average_precision_score(yt,p),accuracy=accuracy_score(yt,pred),precision=precision_score(yt,pred,zero_division=0),recall=recall_score(yt,pred,zero_division=0),f1=f1_score(yt,pred,zero_division=0),brier=brier_score_loss(yt,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    joblib.dump(model,MODELS/f'{target}.joblib')
    example={c:(train[c].mode().iloc[0] if c in cats else float(train[c].median())) for c in features}
    options={c:sorted(train[c].dropna().unique().tolist()) for c in cats}
    spec=dict(stage=stage,target=target,features=features,categorical=cats,threshold=t,example=example,options=options,weighted=weighted)
    (MODELS/f'{target}.json').write_text(json.dumps(spec,indent=2,default=lambda v:v.item()))
    pd.DataFrame({'actual':yt.to_numpy(),'score':p,'prediction':pred.astype(int)}).to_csv(RESULTS/f'{target}_predictions.csv',index=False)
    print(target, 'AUC',round(row['roc_auc'],4),'F1',round(row['f1'],4),flush=True)
    return row

def main():
    global candidate_rows
    candidate_rows=[]; rows=[]
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    d=vital_cohort(); y=d.postoperative_aki
    tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(d,y,d.subjectid)); train=d.iloc[tr]; test=d.iloc[te]
    assert not set(train.subjectid)&set(test.subjectid)
    # Explicit preoperative variables; do not include intraoperative or postoperative values.
    features=['age','sex','bmi','preop_htn','preop_dm','preop_cr','asa','emop','department','optype','preop_ecg','preop_pft','preop_hb','preop_plt','preop_pt','preop_aptt','preop_na','preop_k','preop_gluc','preop_alb','preop_ast','preop_alt','preop_bun']
    cats=['sex','asa','emop','department','optype','preop_ecg','preop_pft']
    cv=list(StratifiedGroupKFold(4,shuffle=True,random_state=43).split(train,train.postoperative_aki,train.subjectid))
    rows.append(train_one('1 - Early AKI','postoperative_aki',train,test,features,cats,cv=cv))
    train,val,test=[pd.read_csv(DATA/f'real_{s}.csv') for s in ('train','validation','test')]
    features=['age_int','femalesex','hospital','ckd_pmhx','chf_pmhx','dm_pmhx','htn_pmhx','cirrhosis_pmhx','baseline_creat','age_over_90']
    for t in ['aki_progression14','dialysis14','death14','primary_outcome']:
        rows.append(train_one('2 - AKI complications',t,train,test,features,['hospital'],validation=val))
    d=pd.read_csv(DATA/'crrt.csv')
    excluded={'P_24h','Delta_P','P24h_3groups','CRRT_dose','Death_90D','time_to_death_90D','Death_28D','time_to_death_28D','P0h_3groups'}
    features=[c for c in d if c not in excluded]
    for t in ['Death_28D','Death_90D']:
        train,test=train_test_split(d,test_size=.2,random_state=42,stratify=d[t]); cv=StratifiedKFold(5,shuffle=True,random_state=42)
        rows.append(train_one('3 - CRRT mortality',t,train,test,features,['CRRTcause','AKIcause','AKIN'],cv=cv))
    pd.DataFrame(rows).to_csv(RESULTS/'comparison.csv',index=False); pd.DataFrame(candidate_rows).to_csv(RESULTS/'candidate_selection.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': main()
