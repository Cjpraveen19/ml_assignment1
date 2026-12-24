"""Run from the repo. Only aggregate outputs belong in git."""
from pathlib import Path
import os,json,re,sys,zipfile
import numpy as np,pandas as pd,sklearn
from sklearn.model_selection import GroupKFold,StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'work/outputs'
OUT.mkdir(exist_ok=True,parents=True)
def warehouse():
    import duckdb
    cache=OUT/'private-grain-v2-v20260703-may-june.parquet'
    con=duckdb.connect()
    if cache.exists(): return con.read_parquet(str(cache)).df()
    token=os.environ.get('HF_TOKEN','')
    if not re.fullmatch('hf_[A-Za-z0-9]+',token): raise ValueError('Set HF_TOKEN privately after accepting warehouse access.')
    con.execute('SET threads=3')
    con.execute("SET memory_limit='4GB'")
    con.execute('INSTALL httpfs')
    con.execute('LOAD httpfs')
    try: con.execute("CREATE SECRET fly (TYPE huggingface,TOKEN '"+token+"')")
    except Exception: raise RuntimeError('Cannot register the warehouse secret.') from None
    base='hf://datasets/FlyRank/internship-warehouse/'
    fact=base+'fact_content_daily_performance/'
    paths=[fact+'month=2026-'+m+'/*.parquet' for m in ['05','06']]
    con.execute(f"CREATE VIEW daily AS SELECT * FROM read_parquet({paths})")
    con.execute(f"CREATE VIEW clients AS SELECT * FROM read_parquet('{base}dim_clients.parquet')")
    fields={x[0] for x in con.execute('describe daily').fetchall()}
    flag=next((x for x in ('gsc_data_available','gsc_available','has_gsc_data') if x in fields),None)
    if not flag: raise ValueError('Check search coverage field against this release before proceeding.')
    assert con.sql('select count(*)=count(distinct client_hash_id) from clients').fetchall()[0][0]
    con.execute(f"""CREATE TEMP TABLE panel AS
    WITH measurements AS (
      SELECT client_hash_id AS client_id, content_hash_id AS content_id,
        CAST(report_date AS DATE) AS day_key, {flag} AS available,
        gsc_impressions AS impressions,
        CASE WHEN report_date < DATE '2026-06-01' THEN gsc_clicks END AS prior_clicks,
        COUNT(*) AS copies
      FROM daily
      WHERE report_date >= DATE '2026-05-02' AND report_date < DATE '2026-07-01'
      GROUP BY 1,2,3,4,5,6
    )
    SELECT client_id,content_id, SUM(copies) AS original_rows,
      COUNT(*) AS records, COUNT(DISTINCT day_key) AS days_seen,
      MIN(day_key) AS first_seen, MAX(day_key) AS last_seen,
      COUNT(*) FILTER(WHERE day_key < DATE '2026-06-01' AND available IS TRUE
          AND impressions>=0 AND prior_clicks>=0) AS pre,
      COUNT(*) FILTER(WHERE day_key >= DATE '2026-06-01' AND available IS TRUE
          AND impressions>=0) AS post,
      SUM(impressions) FILTER(WHERE day_key < DATE '2026-06-01') AS imp,
      SUM(prior_clicks) AS clicks,
      SUM(impressions) FILTER(WHERE day_key >= DATE '2026-06-01') AS later
    FROM measurements GROUP BY 1,2""")
    counts=con.sql("""SELECT SUM(original_rows), SUM(original_rows-records),
        COUNT(*) FILTER(WHERE records>days_seen AND client_id IS NOT NULL AND content_id IS NOT NULL),
        SUM(original_rows) FILTER(WHERE client_id IS NULL OR content_id IS NULL)
        FROM panel""").fetchall()[0]
    audit=dict(zip(['source_rows','repeated_measurements','conflicting_items','missing_key_rows'],[int(x or 0) for x in counts]))
    print('Page-day audit:',audit,file=sys.stderr,flush=True)
    (OUT/'warehouse-grain.json').write_text(json.dumps(audit,indent=2))
    data=con.sql("""SELECT p.* FROM panel p JOIN clients c ON p.client_id=c.client_hash_id
    WHERE c.gsc_data_start<=DATE '2026-05-02' AND p.pre=30
    AND p.content_id IS NOT NULL AND p.records=p.days_seen""").df()
    assert data.records.eq(data.days_seen).all()
    assert data.days_seen.le(60).all()
    if data.empty: raise ValueError('No fully covered pages. Inspect release before changing inclusion criteria.')
    con.register('aggdata',data)
    con.execute("COPY aggdata TO '"+str(cache).replace("'","''")+"' (FORMAT PARQUET)")
    return data

def load(mode):
    if mode=='warehouse':
        a=warehouse()
        print('Prior-eligible items:',len(a),'missing full outcome coverage:',int(a.post.ne(30).sum()))
        d=a[a.post.eq(30)].copy()
        if d.client_id.nunique()<5 or len(d)<250:
            raise ValueError(f'Complete 60-day coverage leaves {len(d)} items and {d.client_id.nunique()} clients. Recheck coverage before fitting.')
        assert d.days_seen.eq(60).all()
    else:
        assert mode=='pilot'
        d=pd.read_csv(ROOT/'data/raw/content_refresh_anonymized.csv').rename(columns={
        'impressions_prev_30d':'imp','clicks_prev_30d':'clicks','impressions_last_30d':'later'})
        assert (5*d.later<4*d.imp).eq(d.trend_direction.eq('down')).all()
    d=d[['client_id','content_id','imp','clicks','later']].sort_values(['client_id','content_id']).reset_index(drop=True)
    assert not d.duplicated(['client_id','content_id']).any() and not d.isna().any().any()
    assert d.client_id.nunique()>=5 and d[['imp','clicks','later']].ge(0).all().all()
    d[['imp','clicks','later']]=d[['imp','clicks','later']].astype('int64')
    return d

def inputs(d):
    i,c=d.imp,d.clicks
    return pd.DataFrame(dict(impressions=i,clicks=c,ctr=100*c/i.clip(lower=1),exposed=i.gt(0).astype(int)))
def score(d,grouped=True,leak=False):
    X=inputs(d); y=(5*d.later<4*d.imp).astype(int)
    pd.testing.assert_frame_equal(X,inputs(d[['imp','clicks']]))
    if leak: X['forbidden']=y
    g=d.client_id
    folds=GroupKFold(5) if grouped else StratifiedKFold(5,shuffle=True,random_state=42)
    prior=(d.imp.ge(500)&(d.clicks*200<d.imp)).astype(int)
    rule=d.imp+prior*(1+d.imp.max())
    records=[]; importance=[]; queue=[]
    for f,(tr,te) in enumerate(folds.split(X,y,g if grouped else None),1):
        if grouped: assert set(g.iloc[tr]).isdisjoint(g.iloc[te])
        assert len(te)>=50
        model=RandomForestClassifier(n_estimators=60,min_samples_leaf=40,max_depth=8,random_state=42,n_jobs=2)
        model.fit(X.iloc[tr],y.iloc[tr])
        importance.append(model.feature_importances_)
        q=d.iloc[te].copy()
        q['model']=model.predict_proba(X.iloc[te])[:,1].round(12)
        q['rule']=rule.iloc[te];q['decline']=y.iloc[te];q['fold']=f
        q['tie']=np.random.default_rng(42+f).random(len(q))
        r=dict(fold=f,pages=len(q),clients=q.client_id.nunique(),rate=q.decline.mean())
        for method in ['rule','model']:
            z=q.sort_values([method,'imp','clicks','tie'],ascending=[False,False,True,True])
            for k in [20,50]:r[method+str(k)]=int(z.head(k).decline.sum())
            r[method+'auc']=roc_auc_score(y.iloc[te],q[method]) if q.decline.nunique()>1 else np.nan
        z=z.copy();z['rank']=np.arange(1,len(z)+1)
        z['reason']=np.select([z.imp.eq(0),z.imp.lt(100),z.clicks*200<z.imp],
            ['no_exposure','thin_history','low_ctr'],default='visible')
        z['action']=z.reason.map(dict(no_exposure='Verify coverage',thin_history='Monitor another window',low_ctr='Inspect snippet and query intent',visible='Check demand and seasonality'))
        queue.append(z);records.append(r)
    return pd.DataFrame(records),pd.concat(queue),pd.Series(np.mean(importance,axis=0),index=X.columns)
if __name__=='__main__':
    d=load('pilot');t,q,v=score(d);print(t.to_string(index=False),v)
    print(q[q['rank']<=50].groupby('reason').decline.agg(['size','sum']))
