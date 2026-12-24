"""Generate and run the notebooks. No raw records enter public outputs."""
from study import *
import contextlib,io
mode=sys.argv[1]
assert mode in ['pilot','warehouse']
def write(name,title,parts):
 cells=[]; ns={}; count=0
 for n,src in enumerate(['# '+title+'\n\nRefresh / Content Opportunity Scoring · '+mode+' · Run inside the project with work/scripts present.']+sum(([m,v] for m,v in parts),[])):
    code=n%2==0 and n>0
    cell=dict(cell_type='code' if code else 'markdown',source=src.splitlines(True),metadata={},id='step-'+str(n))
    if code:
        count+=1
        with contextlib.redirect_stdout(io.StringIO()) as buff:exec(compile(src,'cell','exec'),ns)
        cell.update(execution_count=count,outputs=[dict(output_type='stream',name='stdout',text=buff.getvalue().splitlines(True))])
    cells.append(cell)
 b=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')},cells=cells)
 (ROOT/'work/notebooks'/(name+'.ipynb')).write_text(json.dumps(b,indent=1)+'\n')
 print('Executed',name,flush=True)
setup="""from pathlib import Path
import sys
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'work/scripts/study.py').exists())
sys.path.insert(0,str(root/'work/scripts'))
from study import load,score,inputs,pd,np,OUT
mode='"""+mode+"""'
d=load(mode)
print('Rows, clients:',len(d),d.client_id.nunique())"""
target="""y=(5*d.later<4*d.imp).astype(int)
print('Declines:',y.sum(),'| base rate:',round(y.mean(),4))"""
compare="""t,q,v=score(d)
print(t.round(4).to_string(index=False))
print('Mean precision@50 (rule, model) and mean random rate:', t.rule50.mean()/50,t.model50.mean()/50,t.rate.mean())
print('Mean precision@20:', t.rule20.mean()/20,t.model20.mean()/20)
print('Mean split importance:', v.round(4).to_dict())"""
check="""pd.testing.assert_frame_equal(inputs(d),inputs(d[['imp','clicks']]))
assert not d.duplicated(['client_id','content_id']).any()
print('Unique keys. Only prior counts required. No trend fields or product flags.')"""
errors="""top=q[q['rank']<=50]
print(top.groupby('reason').decline.agg(['size','sum']))
print('False alarms by history band')
print(top.loc[top.decline==0,'imp'].value_counts(bins=[-1,99,499,1999,9999,np.inf]).to_string())
print('Examples (fold, rank, reason only)')
print(top.loc[top.decline==0,['fold','rank','reason']].head(3).to_string(index=False))"""
review="""top=q[q['rank']<=50]
print(top.groupby(['reason','action']).size())
print('Clients per queue:',top.groupby('fold').client_id.nunique().tolist())"""
export="""q.to_csv(OUT/'private-ranked-queue.csv',index=False)
from paper import render
render(mode,d,t,q,v)"""
if mode=='pilot':
 write('w01_research_question','ML-02 | Prioritising content review',[
 ('## 1. Lane\nI chose refresh scoring because an editor can only investigate a small number of pages at a time.',setup),
 ('## 2. Research question\nWhich ranking finds more declines in 50 reviews? A false alarm costs a review slot. A miss delays attention. A decline means over 20% fewer impressions in the following 30 days.',target),
 ('## 3. Starter evidence\nOne row is one page. Only the earlier window can guide the choice.',"print(d[['imp','clicks']].describe().round(1))"),
 ('## 4. Limits\nA measured drop does not identify a cause or guarantee recovery after editing.',check)])
write('w05_model','ML-08 | Learning a review ranking',[
 ('## 1. Method\nA random forest can capture interactions between exposure and click rate. I rank by its positive score. The fixed rule favours 500+ impressions and CTR below 0.5%, then higher reach.',setup),
 ('## 2. Split\nEach client appears in one of five test folds. I check key uniqueness and isolate earlier measurements. The target is a drop over 20% in the next 30 days.',target+'\n'+check),
 ('## 3. Comparison\nColumns ending 20 or 50 count hits at that budget. AUC assesses all pairs. Both queues use the same test pages.',compare),
 ('## 4. Errors\nImpressions set the denominator, exposure distinguishes pages that can decline, and click rate and clicks capture past response. Low CTR may reflect a broad query, limited history makes ratios unstable and a stable page may keep its audience. Inspect false alarms before recommending edits.',errors)])
write('w06_validation_audit','ML-09 | Audit the evidence',[
 ('## 1. Two questions for the March 2026 FlyRank report\nThe falling cohort was older on average. Does that difference persist within brands after matching prior exposure? The report links the rebound among older pages to refreshed content. Were pages chosen because they were already stronger? Both findings use observed performance. Neither contrast isolates the effect of an edit.',setup),
 ('## 2. Split sensitivity\nRandom rows can mix clients. Compare mean Precision@50 within each split against its own rule. Different populations prevent attribution of the entire gap to client overlap.',compare+"""
r,_,_=score(d,False)
print('Random rows: rule, model, base',r.rule50.mean()/50,r.model50.mean()/50,r.rate.mean())"""),
 ('## 3. Leakage attack\nInject the answer solely as a diagnostic and discard this run. A high result here is invalid. The real inputs end before the outcome window.',check+"""
bad,_,_=score(d,True,True)
print('Forbidden control mean AUC vs clean:',bad.modelauc.mean(),t.modelauc.mean())"""),
 ('## 4. Claim rewrite\nReplace “refreshing these pages will recover traffic” with the measured comparison below. No intervention was assigned.',"""print(f'Across five held-out client groups, the model selected {t.model50.sum()} declines in 250 slots and the rule selected {t.rule50.sum()}.')""")])
write('w07_action_playbook','ML-10 | Editorial action playbook',[
 ('## 1. Reason codes\nRank within each held-out queue, then inspect the reason. Low CTR means less than 0.5% with at least 100 impressions. Thin history means 1–99. Zero exposure requires a coverage check.',setup+'\n'+compare+'\n'+review),
 ('## 2. Intended use\nEditors start with 20, then review the next 30. These historical queues test a policy. They are not live production scores.',"print(q[q['rank']<=20].groupby('fold').decline.agg(['sum','size']))"),
 ('## 3. Human checks\nConfirm seasonality, query mix and tracking. Never automate rewrites, redirects or deletion. Keep identifiers inside the private workflow.',errors),
 ('## 4. Monitoring\nAfter each 30-day outcome window, pause expansion below 70% precision or if the rule ties or wins. Check shift and coverage before retraining.',"print('Folds meeting both gates:',((t.model50>=35)&(t.model50>t.rule50)).sum())"),
 ('## 5. Exports\nLocal CSV contains pseudonyms and observed outcomes for auditing only. Publish just the aggregated metrics and charts.',export)])
write('capstone','Which pages should an editor review first?',[
 ('## 1. Question\nCan a forest find more declining pages than a fixed rule with only 50 reviews per queue?',setup),
 ('## 2. Data\n'+('Starter CSV. Days 60–31 back versus 30–1. No calendar dates.' if mode=='pilot' else 'FlyRank warehouse daily fact and client dimension. May 2–31 versus June 1–30, 2026. Require complete search coverage in both windows. Exclusion of missing outcomes risks survivorship bias.'),target),
 ('## 3. Methodology\nInputs are earlier impressions, clicks, CTR and an exposure flag. A drop over 20% defines decline. The Week 4 rule favours 500+ impressions and CTR below 0.5%. Compare with a 60-tree forest, maximum depth 8, minimum leaf 40, seed 42. Each client is held out once.',check),
 ('## 4. Results\nThe 20 and 50 columns are hit counts. Give each queue equal weight.',compare),
 ('## 5. Limitations\nA single period cannot establish future performance. Zero exposure makes decline impossible. Concentrated queues may obscure client differences. No causal inference.',errors),
 ('## 6. Ranked recommendations\nCheck coverage before changing content. Inspect intent and snippets for low CTR. Review seasonal demand before escalating. No automatic changes.',review),
 ('## 7. Paper artifacts\nGenerate the comparison charts and record the fold-level metrics. See work/RUN.md for the release workflow.',export)])
