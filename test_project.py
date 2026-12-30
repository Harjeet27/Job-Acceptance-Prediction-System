import json
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from storage import load
from sqlalchemy import create_engine

root = Path('results')
d = pd.read_csv(root/'clean.csv')
assert len(d)==50000 and not d.duplicated().any()
info = json.loads((root/'checks.json').read_text())
assert not set(info['features']).intersection({'status','age_years','gender','placed'})
assert not d[info['features']].duplicated().any()
m = pd.read_csv(root/'metrics.csv')
assert (m[['tn','fp','fn','tp']].sum(axis=1)==m.stage.map({'validation':5000,'test':10000})).all()
v = m[m.stage=='validation']
assert info['winner']==v.loc[v.pr_auc.idxmax(),'model']
assert m.iloc[-1].accuracy>m.iloc[-2].accuracy
load(create_engine('sqlite://'))
app = AppTest.from_file('app.py',default_timeout=90).run()
assert not app.exception and app.metric[0].value=='50,000',app.exception
app.multiselect[0].select('Tier 1').run()
assert not app.exception and app.metric[0].value==format(d.company_tier.eq('Tier 1').sum(),','),app.exception
app.selectbox[0].select('technical_score_band').run()
assert not app.exception,app.exception
assert any(m.label=='Held-out test accuracy' for m in app.metric)
print('PASS data, splits, metrics, SQL and dashboard controls')
