"""Run from the project folder. No applicant-level predictions are exported."""
import json
import pandas as pd
import numpy as np
from sklearn import metrics as m
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits
from prepare import prepare, OUT

seed = 42
x,y,checks = prepare()
def split(idx,fraction):
    return train_test_split(idx,test_size=fraction,random_state=seed,stratify=y.loc[idx])

rest,test = split(x.index,.2)
train,hold = split(rest,.25)
cal,val = split(hold,.5)
parts = [train,cal,val,test]
assert not x.duplicated().any()
checks['split_sizes'] = list(map(len,parts))
checks['overlap'] = 0
checks['features'] = list(x)
num = x.select_dtypes('number').columns
cat = x.columns.difference(num)
def pipeline(model):
    pre = ColumnTransformer([
        ('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),num),
        ('category',make_pipeline(SimpleImputer(strategy='constant',fill_value='Unknown'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)])
    return make_pipeline(pre,model)

models = {'Majority':None,'Logistic':LogisticRegression(max_iter=500),
          'Random forest':RandomForestClassifier(n_estimators=100,min_samples_leaf=12,n_jobs=2,random_state=seed),
          'Gradient boosting':HistGradientBoostingClassifier(max_iter=100,random_state=seed)}
rows = []
def evaluate(name,stage,idx,p):
    t = y.loc[idx]
    pred = p>=.5
    tn,fp,fn,tp = m.confusion_matrix(t,pred).ravel()
    precision,recall,f1,_ = m.precision_recall_fscore_support(t,pred,average='binary',zero_division=0)
    rows.append(dict(model=name,stage=stage,accuracy=m.accuracy_score(t,pred),precision=precision,
        recall=recall,f1=f1,roc_auc=m.roc_auc_score(t,p),pr_auc=m.average_precision_score(t,p),
        brier=m.brier_score_loss(t,p),tn=tn,fp=fp,fn=fn,tp=tp))
    return rows[-1]['pr_auc']

fitted = {}
with threadpool_limits(2):
    for name,model in models.items():
        if model is None:
            evaluate(name,'validation',val,np.full(len(val),y.loc[train].mean()))
            continue
        obj = pipeline(model).fit(x.loc[train],y.loc[train])
        fitted[name] = obj
        evaluate(name,'validation',val,obj.predict_proba(x.loc[val])[:,1])
    winner = max(rows[1:],key=lambda r:r['pr_auc'])['model']
    best = fitted[winner]
    def logits(idx):
        p = best.predict_proba(x.loc[idx])[:,1].clip(1e-7,1-1e-7)
        return np.log(p/(1-p)).reshape(-1,1)
    sigmoid = LogisticRegression(C=1000).fit(logits(cal),y.loc[cal])
    scores = sigmoid.predict_proba(logits(test))[:,1]
    checks['winner'] = winner
    checks['below_20'] = float((scores<.2).mean())
    observed,estimated = calibration_curve(y.loc[test],scores,n_bins=10,strategy='quantile')
    pd.DataFrame(dict(estimated=estimated,observed=observed)).to_csv(OUT/'calibration.csv',index=False)
    for name,obj in fitted.items():
        evaluate(name,'test',test,obj.predict_proba(x.loc[test])[:,1])
    evaluate('Majority','test',test,np.full(len(test),y.loc[train].mean()))
    evaluate(winner+' calibrated','test',test,scores)
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False),flush=True)
    table.to_csv(OUT/'metrics.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    perm = permutation_importance(best,x.loc[test],y.loc[test],scoring='average_precision',
                                  n_repeats=5,random_state=seed)
    pd.DataFrame(dict(feature=x.columns,drop=perm.importances_mean,sd=perm.importances_std)).sort_values('drop',ascending=False).to_csv(OUT/'importance.csv',index=False)
