from study import ROOT,OUT,pd,np,sklearn,json
repo='https://github.com/Cjpraveen19/ml_assignment1'
def render(mode,d,t,q,v):
    pilot=mode=='pilot'
    assert mode in ('warehouse','pilot')
    folder=ROOT/('work/preview' if pilot else 'docs')
    folder.mkdir(exist_ok=True,parents=True)
    tag='Starter study · preliminary' if pilot else 'Warehouse study · May–June 2026'
    source=('The anonymised starter CSV (content_refresh_anonymized.csv) contains one row per item. I used days 60–31 before the snapshot as history and days 30–1 as outcomes. No calendar dates were supplied. This pilot does not use the full warehouse.' if pilot else
    'I used the July 2026 release. I queried the May and June 2026 partitions of fact_content_daily_performance in FlyRank/internship-warehouse and joined dim_clients for search coverage. I used 2–31 May as history and 1–30 June as the outcome window. I required search history by 2 May and 30 observed search days per window. This removes incomplete histories, including pages that disappear during June. The findings apply only to continuously measured pages. I counted repeated page-day measurements once when the fields used agreed. I excluded missing keys and entire items with conflicting measurements, which may change the mix of pages.')
    if not pilot:
        audit=json.loads((OUT/'warehouse-grain.json').read_text())
        source+=f" Across {audit['source_rows']:,} source rows, the audit counted {audit['repeated_measurements']:,} repeated measurements, {audit['missing_key_rows']:,} rows with missing keys and {audit['conflicting_items']:,} conflicting items. Counts can overlap."
    base=t.rate.mean();model=t.model50.sum()/250;rule=t.rule50.sum()/250
    top=q[q['rank']<=50];lead=v.idxmax()
    counts=top.groupby('fold').client_id.nunique()
    stats=dict(mode=mode,rows=len(d),clients=d.client_id.nunique(),declines=int(q.decline.sum()),folds=json.loads(t.to_json(orient='records')),importance=v.to_dict(),queue_clients=counts.tolist(),actions=top.reason.value_counts().to_dict(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__)
    (OUT/(mode+'-metrics.json')).write_text(json.dumps(stats,indent=2))
    names={'rule':'Fixed rule','model':'Random forest','rate':'Random selection'}
    def bar(label,val,color):
        return f'<div class="bar"><span>{label}</span><div><i style="width:{100*val:.3f}%;background:{color}"></i></div><b>{val:.1%}</b></div>'
    colors=['#2556a5','#bc5429','#747975']
    bars=''.join(bar(names[key],val,color) for key,val,color in zip(['model','rule','rate'],[model,rule,base],colors))
    folds=''.join(f'<tr><th>{r.fold:.0f}</th><td>{r.pages:,.0f}</td><td>{r.rate:.1%}</td><td>{r.rule50:.0f}</td><td>{r.model50:.0f}</td></tr>' for r in t.itertuples())
    lines=''.join(f'<div class="pair"><b>Fold {r.fold}</b><div><i style="width:{2*r.model50}%"></i><i style="width:{2*r.rule50}%"></i></div><span>{r.model50} / {r.rule50}</span></div>' for r in t.itertuples())
    actions={'low_ctr':'Inspect search snippets and intent. A low click rate can reflect broad queries or weak position. Check both before rewriting.',
    'visible':'Check recent demand, seasonality and competing pages. Preserve material that still answers the query.',
    'thin_history':'Wait for another window. A small change in impressions can move a low-volume page across the threshold.',
    'no_exposure':'Verify measurement first. A page starting at zero cannot fall further under this label.'}
    rec=''.join(f'<li><b>{k.replace("_"," ").capitalize()} · {n} of 250</b><br>{actions[k]}</li>' for k,n in top.reason.value_counts().items())
    choice='Test the model in a limited editorial pilot' if model>=0.70 and model>max(base,rule) else 'Keep the current process while testing alternatives'
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which pages should an editor review first? | Search intelligence</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#fcfbf7;color:#152842;font:18px/1.6 Georgia,serif}}main{{max-width:820px;margin:auto;padding:30px 6% 80px}}@media(min-width:950px){{main{{padding:45px 20px 90px}}}}
header,nav,figure,table,small,.tag,footer{{font:14px/1.55 system-ui,sans-serif}}header,nav{{display:flex;justify-content:space-between;flex-wrap:wrap;gap:14px;padding:14px 0;border-bottom:1px solid #b7bfca}}header{{border-top:5px solid #16345a;font-weight:650}}a{{color:#204f9d;text-underline-offset:4px}}h1{{font-size:clamp(41px,7vw,74px);font-weight:500;line-height:1.04;letter-spacing:-.04em;margin:45px 0 25px}}h2{{font-size:30px;line-height:1.15;margin:45px 0 12px;font-weight:500}}.tag{{color:#98411e;font-weight:700;letter-spacing:.07em}}p{{margin:10px 0 16px}}figure{{margin:25px 0;border-block:1px solid #aeb8c6;padding:20px 0}}figcaption{{margin-top:16px}}.bar,.pair{{display:grid;grid-template-columns:135px 1fr 65px;align-items:center;margin:15px 0;gap:9px}}.bar div{{background:#ecebe6}}i{{display:block;height:16px;background:#2556a5}}.pair i{{height:8px;margin:3px 0}}.pair i+i{{background:#bc5429}}.bar b,.pair span{{text-align:right}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{border-bottom:1px solid #ccd1d6;text-align:right;padding:8px 2px}}th:first-child{{text-align:left}}li{{margin:12px 0}}footer{{border-top:2px solid;margin-top:45px;padding-top:20px}}@media(max-width:520px){{.bar,.pair{{grid-template-columns:86px 1fr 54px;font-size:12px}}table{{font-size:12px}}}}@media print{{figure,table,li{{break-inside:avoid}}nav{{display:none}}}}
</style><main><header><span>SEARCH INTELLIGENCE &nbsp; / &nbsp; CONTENT REFRESH</span><span>{tag}</span></header>
<h1>Which pages should an editor review first?</h1>
<div class="tag">ABSTRACT</div><p>Can a model find more pages losing search visibility than a fixed editorial rule? I studied {len(d):,} content items across {d.client_id.nunique()} clients. I compared a random forest with a visibility and click-through rule on five groups of held-out clients. Across five queues of 50, the model identified {t.model50.sum()} declining pages and the rule identified {t.rule50.sum()}. The aim is to focus human investigation where time is limited.</p>
<nav><a href="#data">Data</a><a href="#method">Method</a><a href="#results">Results</a><a href="#actions">Playbook</a><a href="#code">Reproduce</a></nav>
<h2>Introduction · A budget of 50 reviews</h2><p>An editor who chooses a false alarm has one less slot for a page actually losing visibility. I asked how many real declines each queue captures. A page may lose impressions when demand falls even if the content is still useful.</p>
<h2 id="data">Data and coverage</h2><p>{source}</p><p>I excluded page text, search queries, product decisions and overlapping 90-day totals. Identifiers were used only to separate clients, check unique pages and reconnect private recommendations. Search counts alone avoid treating gaps in analytics tracking as zero engagement.</p>
<h2 id="method">Methodology</h2><p>A decline means impressions fell by more than 20% from the earlier window. The rule prioritises at least 500 earlier impressions with a click-through rate below 0.5%, sorting each tier by exposure. Fewer clicks break exposure ties.</p>
<p>The forest uses earlier impressions, clicks, click-through rate and a positive-exposure indicator. Zero exposure gets a zero rate and a separate flag. I used 60 trees, depth 8, minimum leaf size 40 and seed 42. A feature check removes all later fields and requires identical inputs.</p>
<p>GroupKFold keeps each client in one test fold. Both methods rank exactly the same pages in each fold. I break equal scores by higher impressions, fewer clicks and a seeded random tie-break. Precision@50 counts declines among 50 picks. The random comparator averages the five fold rates equally because every queue has the same budget.</p>
<h2 id="results">Results · {t.model50.sum()} versus {t.rule50.sum()} declines</h2>
<figure><b>Share of selected pages that declined · 0–100%</b>{bars}<figcaption>The model’s difference from the rule was {(model-rule)*100:+.1f} percentage points. At 20 slots the model found {t.model20.sum()} of 100 versus {t.rule20.sum()} for the rule.</figcaption></figure>
<figure><b>Declines per 50 reviews · blue model / orange rule</b>{lines}<figcaption>The model outscored the rule in {(t.model50>t.rule50).sum()} of five folds. These are client groups of different sizes.</figcaption></figure>
<table><thead><tr><th>Fold</th><th>Pages</th><th>Base rate</th><th>Rule / 50</th><th>Model / 50</th></tr></thead><tbody>{folds}</tbody></table>
<h2>Limitations</h2><p>Only {counts.min()} to {counts.max()} clients appeared in each model queue. A pooled ranking may concentrate attention on a few clients. The leading split-importance feature was {lead}. Earlier exposure also defines the denominator, and zero-exposure pages cannot decline. This can make separation look easier.</p>
<p>The action counts below describe the mix of reviewed pages. The private queue ranks individual items within each fold. These folds test transfer across clients in one period. The analysis is exploratory. It cannot establish future performance, Google’s ranking mechanism or the effect of editing a page.</p>
<h2 id="actions">Ranked recommendations</h2><ol><li><b>{choice}.</b> Review the first 20 scores, then the remaining 30. Check the client mix before allocating staff time.</li>{rec}<li><b>Measure the next queue.</b> After 30 days compare the same 50-slot budget with the frozen rule. Pause expansion if precision falls below 70% or fails to beat the rule. Never automatically rewrite or remove a page.</li></ol>
<h2 id="code">Reproducibility</h2><p>Open the <a href="{repo}">repository</a> and follow the <a href="{repo}/blob/main/work/RUN.md">run instructions</a>. See the <a href="{repo}/blob/main/work/notebooks/capstone.ipynb">capstone notebook</a> and <a href="{repo}/blob/main/work/notebooks/w06_validation_audit.ipynb">validation audit</a>. Run mode: {mode}. Scikit-learn {sklearn.__version__}.</p>
<footer><b>Acknowledgments &amp; data credit</b><p><a href="https://flyrank.ai">Built on the FlyRank ML Internship dataset</a></p></footer></main></html>"""
    (folder/'index.html').write_text(html,encoding='utf-8')
    print(tag, '·',len(d),'items · HTML and summary saved')
