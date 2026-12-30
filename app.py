"""Aggregate placement dashboard."""
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

title = 'Job Acceptance Prediction System'
st.set_page_config(page_title=title,layout='wide')
root = Path(__file__).parent/'results'
@st.cache_data
def read(name,stamp):
    return pd.read_csv(root/(name+'.csv'))
def data(name):
    return read(name,(root/(name+'.csv')).stat().st_mtime_ns)
def label(k):
    return k.replace('_',' ').title().replace('Ssc','SSC').replace('Hsc','HSC')

st.caption('HR Analytics')
st.title(title)
st.info('Placement is the educational proxy. Actual offer acceptance, dropout, interview scores and employability tests are unavailable. For aggregate study only. Never use for hiring or ranking.')
d = data('analysis')
st.sidebar.header('Explore a cohort')
st.sidebar.caption('Filters apply to Overview and Scores. Clear a filter to include all values.')
for k in ['company_tier','experience','competition_level','skills_match_percentage_band','degree_specialization']:
    selected = st.sidebar.multiselect(label(k),sorted(d[k].unique()))
    if selected:
        d = d[d[k].isin(selected)]
if len(d)<20:
    st.warning('Fewer than 20 records. Broaden the filters to display results.')
    st.stop()
a,b,c,e = st.columns(4)
a.metric('Total candidates',f'{len(d):,}')
b.metric('Placement rate',f'{d.placed.mean():.1%}')
c.metric('Average skills match',f'{d.skills_match_percentage.mean():.1f}%')
e.metric('Placed',f'{d.placed.sum():,}')
overview,scores,model,audit = st.tabs(['Overview','Scores','Model results','Data quality'])
def chart(k):
    t = d.groupby(k).placed.agg(['size','mean']).reset_index()
    t = t[t['size']>=20].copy()
    t['rate'] = t['mean']*100
    order = ['Fresher','Junior','Senior','Low','Medium','High','Unknown']
    fig = px.bar(t,x=k,y='rate',text_auto='.1f',hover_data=['size'],category_orders={k:order},
        labels={k:label(k),'rate':'Placed (%)','size':'Records'},color_discrete_sequence=['#09847d'])
    fig.update_layout(height=310,margin=dict(t=20),yaxis_range=[0,100],xaxis_type='category')
    st.plotly_chart(fig,width='stretch')
with overview:
    st.subheader('Placement by group')
    st.caption('Hover for counts. Groups with fewer than 20 observations are omitted. Certificates are capped at 3+.')
    for left,right in [('company_tier','competition_level'),('experience','certificates')]:
        u,v = st.columns(2)
        with u: chart(left)
        with v: chart(right)
with scores:
    st.caption('Low <60, Medium 60 to under 80, High 80+. Academic averages available school and degree marks. Skill mean averages technical, aptitude and communication scores.')
    field = st.selectbox('Placement by score band',[k for k in d if k.endswith('_band') and k!='age_band'],format_func=label)
    chart(field)
    fields = ['technical_score','aptitude_score','communication_score']
    g = d.groupby('skills_match_percentage_band')[fields].agg('mean')
    counts = d.groupby('skills_match_percentage_band').size()
    st.markdown('**Measured skills by match band**')
    st.dataframe(g[counts>=20].rename(columns=label).round(2))
    keys = fields+['skills_match_percentage','ssc_percentage','hsc_percentage','degree_percentage','certifications_count','years_of_experience','placed']
    st.plotly_chart(px.imshow(d[keys].rename(columns=label).corr(),zmin=-1,zmax=1,color_continuous_scale='Tealrose',text_auto='.2f',title='Pearson correlation · available pairs',height=640),width='stretch')
with model:
    info = json.loads((root/'checks.json').read_text())
    metrics = data('metrics')
    accuracy = metrics.loc[(metrics.stage=='test') & (metrics.model==info['winner']+' calibrated'),'accuracy'].item()
    st.metric('Held-out test accuracy',f'{accuracy:.1%}')
    st.subheader(info['winner']+' selected by validation average precision')
    st.caption('Fixed evaluation cohorts. Test set of 10,000. PR area uses average precision. Smaller Brier scores are better. TN, FP, FN and TP show the confusion matrix at 0.50.')
    st.dataframe(data('metrics').round(4),hide_index=True,width='stretch')
    st.metric('Educational high-risk proxy · test scores below 20%',f"{info['below_20']:.1%}")
    st.caption('Arbitrary diagnostic threshold on calibrated placement scores. No dropout inference or individual assessment.')
    l,r = st.columns(2)
    with l:
        fig = px.bar(data('importance').head(8).sort_values('drop'),x='drop',y='feature',error_x='sd',labels={'drop':'Average precision loss','feature':'Input'},title='Permutation importance · five repeats')
        st.plotly_chart(fig,width='stretch')
    with r:
        fig = px.line(data('calibration'),x='estimated',y='observed',markers=True,title='Calibration · ten equal-count groups',labels={'estimated':'Mean score','observed':'Fraction placed'})
        fig.add_shape(type='line',x0=0,y0=0,x1=1,y1=1,line_dash='dot')
        st.plotly_chart(fig,width='stretch')
with audit:
    st.subheader('Full dataset · 51,500 rows to 50,000')
    st.dataframe(data('audit').rename(columns={'Unnamed: 0':'Field'}),hide_index=True)
    st.markdown('**Descriptive checks only · excluded from training**')
    groups = data('groups')
    st.dataframe(groups[groups.feature.isin(['gender','age_band'])][['feature','category','records','rate']].round(4),hide_index=True)
    st.caption('Rates are fractions. Marginal comparisons cannot establish fairness.')
