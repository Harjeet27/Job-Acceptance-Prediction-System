"""Audit and derive descriptive groups without learning any parameters."""
import hashlib
from pathlib import Path
import pandas as pd

OUT = Path('results')
RAW = Path('HR_Job_Placement_Dataset.csv')
SKILLS = ['technical_score','aptitude_score','communication_score']
ACADEMIC = ['ssc_percentage','hsc_percentage','degree_percentage']
EXCLUDE = ['age_years','gender','status']

def prepare():
    OUT.mkdir(exist_ok=True)
    assert hashlib.md5(RAW.read_bytes()).hexdigest() == '059de992bb1acefdb19387fae0d669f8'
    d = pd.read_csv(RAW)
    assert d.shape == (51500,26)
    audit = pd.DataFrame(dict(dtype=d.dtypes, missing=d.isna().sum(), distinct=d.nunique()))
    exact = d.duplicated().sum()
    for k in d.select_dtypes('object'):
        clean = d[k].str.strip().str.lower().str.capitalize()
        audit.loc[k,'changed'] = (clean != d[k])[d[k].notna()].sum()
        d[k] = clean
    d = d.drop_duplicates().reset_index(drop=True)
    assert len(d)==50000 and set(d.status)=={'Placed','Not placed'}
    audit['clean_missing'] = d.isna().sum()
    audit['clean_distinct'] = d.nunique()
    audit.to_csv(OUT/'audit.csv')
    for k in ACADEMIC + SKILLS + ['skills_match_percentage']:
        assert d[k].dropna().between(0,100).all()
    assert d.select_dtypes('number').min().min() >= 0
    fresh = d.years_of_experience.eq(0)
    checks = dict(exact=int(exact),additional=int(1500-exact),
        fresher_with_previous_pay=int((fresh & d.previous_ctc_lpa.gt(0)).sum()),
        fresher_with_layoff=int((fresh & d.layoff_history.eq('Yes')).sum()),
        expected_below_previous=int((d.expected_ctc_lpa<d.previous_ctc_lpa).sum()))
    d.groupby(fresh.rename('zero_years')).agg(lambda x:x.isna().sum()).to_csv(OUT/'missing_by_experience.csv')
    # Keep recorded values for audit. History is ambiguous for zero years.
    d.to_csv(OUT/'clean.csv',index=False)
    x = d.drop(columns=EXCLUDE+['previous_ctc_lpa','layoff_history','employment_gap_months','relevant_experience'])
    y = d.status.eq('Placed').astype(int)
    d['placed'] = y
    d['experience'] = pd.cut(d.years_of_experience,[-1,0,2,100],labels=['Fresher','Junior','Senior'])
    d['age_band'] = pd.cut(d.age_years,[20,24,29,34],labels=['21-24','25-29','30-34'])
    d['academic'] = d[ACADEMIC].mean(axis=1)
    d['skill_mean'] = d[SKILLS].mean(axis=1)
    for k in ACADEMIC+SKILLS+['academic','skill_mean','skills_match_percentage']:
        d[k+'_band'] = pd.cut(d[k],[0,60,80,101],right=False,labels=['Low','Medium','High']).astype('string').fillna('Unknown')
    d['certificates'] = d.certifications_count.clip(upper=3).astype(str).replace('3','3+')
    d.drop(columns=['age_years','gender']).to_csv(OUT/'analysis.csv',index=False)
    d.drop(columns=['age_years']).corr(numeric_only=True).to_csv(OUT/'correlation.csv')
    groups = []
    for key in ['gender','age_band','experience','company_tier','competition_level','certificates','job_role_match','internship_experience']+[k for k in d if k.endswith('_band') and k!='age_band']:
        g = d.groupby(key,observed=True,dropna=False).agg(records=('placed','size'),rate=('placed','mean'),match=('skills_match_percentage','mean'),**{k:(k,'mean') for k in SKILLS})
        groups.append(g.rename_axis('category').reset_index().assign(feature=key))
    pd.concat(groups).to_csv(OUT/'groups.csv',index=False)
    return x,y,checks
