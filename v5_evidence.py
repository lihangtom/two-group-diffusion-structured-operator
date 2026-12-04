"""V5 read-only evidence adapter. Never imports experiment code or times a solver."""
from evidence import ROOT,L,S,js,sha,df,select,span,np
Q=ROOT/'NRMO_EQ34_OPTIMIZED_V5'
V5_ARMS=('M0','M1','M4','M5_24k','M5','S1')
V5_PATHS=(('CPU_FOM','scipy_splu_arpack'),('M4','eager'),('M5','eager'),('M0','graph'),
          ('M1','graph'),('M4','graph'),('M5','graph'),('M5','graph_risk'))
PIN='6ea153f653c84885658f1401ffcb2165f3014c9c4581a88cec8f10cbc5d2ec0b'
FILES=('protocol.json freeze.json blind_manifest.json opened.json gpu_audit.json timing_lock.json '
       'fresh_scores.npz cpu_samples.csv gpu_samples.csv blind_summary.csv cuda_graph_latency.csv '
       'paired_bootstrap_ci.csv canonical_iaea_11a2.csv reliability_certificate.csv risk_coverage.csv').split()

def verify_v5():
    assert sha(Q/'release.json')==PIN
    release=js(Q/'release.json')
    assert set(FILES)<=release['sha'].keys()
    out={}
    def check(root,files):
        for p,digest in files.items():
            path=(root/p).resolve()
            assert path.is_relative_to(ROOT.resolve()),p
            assert sha(path)==digest,p
    def record(name,entries):
        out[Q.name+'/'+name]=dict(sha256=sha(Q/name),entries=entries)
    check(Q,release['sha']);record('release.json',len(release['sha']))
    proto=js(Q/'protocol.json');check(Q,proto['sources']);record('protocol.json',len(proto['sources']))
    assert proto['parents']==release['parents']
    for d in (L,S):
        p=proto['parents'][d.name]
        assert sha(d/'release.json')==p['release'] and sha(d/'protocol.json')==p['protocol']
        assert len(js(d/'release.json')['sha'])==p['items']
    frozen=js(Q/'freeze.json');check(Q,frozen['sha']);record('freeze.json',len(frozen['sha']))
    blind=js(Q/'blind_manifest.json');check(ROOT,blind['excluded'])
    assert blind['freeze']==sha(Q/'freeze.json') and blind['sha']==sha(Q/'blind_test.npz')
    mk,ck=map(set,(blind['material_keys'],blind['center_keys']))
    assert len(mk)==len(blind['material_keys']) and len(ck)==len(blind['center_keys']) and ck<=mk
    for f in blind['excluded']:
        h=js(ROOT/f)
        assert mk.isdisjoint(h['material_keys']) and mk.isdisjoint(h['center_keys']),f
    record('blind_manifest.json',len(blind['excluded'])+2)
    assert js(Q/'opened.json')['manifest']==sha(Q/'blind_manifest.json')
    record('opened.json',1)
    for name in ('gpu_audit.json','timing_lock.json'):record(name,0)
    return out

def summary(arm):
    return select(Q,'blind_summary',arm=arm)
def histories(arm):
    return select(Q,'historical_crosscheck',arm=arm).groupby('role').strict.sum()
def timing(a,e):
    return select(Q,'cuda_graph_latency',arm=a,engine=e)
def cert(n):
    return select(Q,'reliability_certificate',panel='fresh',family='all_states',indicator='calibrated',threshold_pct=n)
def cover():
    return select(Q,'risk_coverage',panel='fresh',family='all_states')
def family_mean(a):
    return [f'{summary(a)[k+"_mean"].mean():.3f}' for k in ('flux','adjoint','power')]

def claims():
    r={}
    def put(k,v,file,rule):
        r['v5_'+k]=dict(value=str(v),source=Q.name+'/'+file,rule=rule)
    def b(k,v,rule):put(k,v,'blind_summary.csv',rule)
    for a,k in [('M5','m5'),('M5_24k','m524'),('M4','m4'),('M0','m0'),('M1','m1'),('S1','s1')]:
        d=summary(a);h=histories(a)
        b(k+'gate',int(d.strict.sum()),a+' sum strict, three families × three seeds')
        b(k+'means',' / '.join(family_mean(a)),a+' macro equal family and seed means, flux / adjoint / power in percent')
        put(k+'history',f"{int(h.history_vs)} / {int(h.history_sign)}",'historical_crosscheck.csv',a+' strict counts on VS / SIGN')
    d=summary('M5')
    for k,c in [('eq','eq_worst_allstates'),('closure','closure_worst_allstates')]:
        b(k,f'{d[c].max():.3e}','M5 max '+c)
    b('physics',int(d.strict_physics.sum()),'M5 sum strict_physics')
    b('sign',f'{d.sign_pct.min():.1f}','M5 minimum over family and seed sign rates')
    b('worst_k',' / '.join(f'{d[k].max():.3f}' for k in ('dual_worst','balance_worst')),'M5 maxima of bilinear / balance errors')
    manifest=js(Q/'blind_manifest.json')
    for k,c in [('states','material_keys'),('mothers','center_keys')]:
        put(k,f'{len(manifest[c]):,}','blind_manifest.json','len '+c)
    for k,c in [('mode','mode')]:put(k,js(Q/'pilot_decision.json')[c],'pilot_decision.json',c)
    trains=[js(Q/f'train_{s}.json') for s in range(3)]
    put('budget',f"{trains[0]['updates']:,}",'train_0.json; '+Q.name+'/train_1.json; '+Q.name+'/train_2.json','common total update budget')
    put('selected',' / '.join(f"{x['chosen_step']:,} ({x['chosen_state'].upper()})" for x in trains),'train_0.json; '+Q.name+'/train_1.json; '+Q.name+'/train_2.json','chosen_step / chosen_state by seed')
    pp=select(Q,'paired_bootstrap_ci',seed='avg3',stat='mean').dropna(subset=['simul_hi'])
    for a in ('M4','S1'):
        p=pp[pp.control==a];value=f'{int((p.simul_hi<0).sum())}/{len(p)}'
        put('win'+a,value,'paired_bootstrap_ci.csv',a+' simultaneous upper limit <0, mean field contrasts')
    put('canonical',f"{select(Q,'canonical_iaea_11a2',arm='M5').dual.max():.3f}",'canonical_iaea_11a2.csv','M5 max bilinear k error vs discrete reference')
    for k,(a,e) in zip(('cpu','m4eager','m5eager','m0graph','m1graph','m4graph','m5graph','riskgraph'),V5_PATHS):
        z=timing(a,e)
        for s,c in [('','p50'),('tail','p95'),('speed','speedup_p50')]:
            put(k+s,f'{z[c].median():.3f}','cuda_graph_latency.csv',a+'/'+e+' median family-by-seed '+c)
    z=timing('M5','graph')
    for k,v,rule in [('rangems',span(z.p50,3),'P50 range'),('tailratio',span(z.speedup_p95,1),'matched CPU/graph P95 range'),
                     ('eagerratio',f"{timing('M5','eager').p50.median()/z.p50.median():.1f}",'M5 eager / graph ratio of median P50s')]:
        put(k,v,'cuda_graph_latency.csv',rule)
    aud=js(Q/'gpu_audit.json')
    for k,v in [('polls',aud['polls']),('equivcount',f"{aud['comparisons']:,}"),('equivmax',f"{aud['max_abs']:.3e}")]:
        put(k,v,'gpu_audit.json','archived full-size equivalence and process monitoring')
    for k,val,rule in [('rho',span(cert(2).spearman,3),'Spearman range'),('auc2',span(cert(2).auroc,3),'>2% AUROC range'),
                       ('auc3',span(cert(3).auroc,3),'>3% AUROC range'),('positives',span(cert(3).positive,0),'>3% count range')]:
        put(k,val,'reliability_certificate.csv','fresh all states calibrated, '+rule)
    c=cover().query("requested==.95")
    co=c[c.rule=='cohort_rank'];de=c[c.rule=='locked_dev_threshold']
    put('worst',span(co.retained_worst,3),'risk_coverage.csv','95% cohort rank retained maxima, range over seeds')
    put('achieved',span(100*de.coverage,3),'risk_coverage.csv','achieved coverage at nominal 95% dev-locked threshold')
    with np.load(Q/'fresh_scores.npz') as a:
        put('features',a['features_0'].shape[1],'fresh_scores.npz','features_0 second dimension')
        gaps=a['gap'];asym=gaps[a['group']=='asymmetric']
        ranks=[100*(asym<=gaps[a[f'M5_{s}'][:,2].argmax()]).mean() for s in range(3)]
        put('gaprank',span(ranks,2),'fresh_scores.npz','Percent of asymmetric states with gap no larger than that of the worst-power state, range across seeds')
    return r
