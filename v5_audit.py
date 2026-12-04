"""Reconstruct V5 summaries from frozen arrays, without importing an experiment module."""
from collections import Counter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
from evidence import *
from v5_evidence import *

SEEDS=range(3)
METRICS=('flux','adjoint','power','face_f','face_a','dual','balance','component',
         'component_peak','opp','opp_true','closure','eq','k_pred','bal_pred','k_ref')
CHECK=Counter()

def close(a,b,name,rtol=1e-9,atol=2e-11):
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,equal_nan=True,err_msg=name)
    CHECK[name]+=np.size(a)

def require(f,name):
    assert f,name
    CHECK[name]+=1

def data(role):
    with np.load(Q/f'{role}_scores.npz',allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def field_results(z,role):
    archival=df(Q,'blind_summary' if role=='fresh' else 'historical_crosscheck')
    names=z['group'];centres=z['center'];state=z['state']
    ids={(c,t):i for i,(c,t) in enumerate(zip(centres,state))}
    for g in G:
        allstates=names==g
        keep=allstates & ((state==0) if g=='ordinary' else True)
        mc=np.unique(centres[keep]);pairs=[c for c in mc if (c,-1) in ids]
        hi=[ids[c,1] for c in pairs];lo=[ids[c,-1] for c in pairs]
        for a in V5_ARMS:
            for s in SEEDS:
                v=z[f'{a}_{s}'];f=v[keep]; row=archival.query('role==@role and arm==@a and seed==@s and family==@g').iloc[0]
                ds=v[hi,10]-v[lo,10];dp=v[hi,9]-v[lo,9];ok=abs(ds)>1e-9
                n=int(ok.sum());hits=int(np.sum(ds[ok]*dp[ok]>0))
                ratio=0.
                for j,m in enumerate(METRICS):
                    if j in (9,10,13,14,15):continue
                    sm=[f[:,j].mean(),np.quantile(f[:,j],.95),f[:,j].max()]
                    close(sm,[row[m+k] for k in ('_mean','_p95','_worst')],'V5 fields and k')
                    if j in (0,1,2):ratio=max(ratio,sm[0],sm[-1]/5)
                    if j in (5,6):ratio=max(ratio,sm[0]/25,sm[-1]/100)
                eq=v[allstates,12].max();cl=v[allstates,11].max()
                strict=ratio<1 and n>0 and hits==n
                close([eq,cl],[row.eq_worst_allstates,row.closure_worst_allstates],'V5 all-state physics',atol=0)
                close([len(f),len(mc),hits,n,100*hits/max(1,n),ratio],
                      [row.n,row.mothers,row.hits,row.defined,row.sign_pct,row.ratio],'V5 paired responses and sizes')
                require((row.numeric,row.strict,row.strict_physics)==(ratio<1,strict,strict and eq<1e-4 and cl<1e-12),'V5 gate flags')

def bootstrap(z):
    nrep=5000;rng=np.random.default_rng(83104);records=[];studentized=[]
    archived=df(Q,'paired_bootstrap_ci').set_index(['family','control','seed','metric','stat'])
    for g in G:
        ix=np.flatnonzero((z['group']==g) & ((z['state']==0) if g=='ordinary' else True))
        rows=np.stack([ix[z['center'][ix]==c] for c in np.unique(z['center'][ix])]);n=len(rows)
        counts=rng.multinomial(n,np.repeat(1/n,n),size=nrep)
        def sample(x):
            y=x[rows];m=y.max(axis=1);o=np.argsort(-m)
            return np.stack([(counts/n)@y.mean(axis=1),m[o[np.argmax(counts[:,o]>0,axis=1)]]]),np.array([y.mean(),y.max()])
        for a in ('M4','S1','M5_24k','M0','M1'):
            for j in (0,1,2,5,6):
                bs=[];pt=[]
                for s in SEEDS:
                    x,p=sample(z[f'M5_{s}'][:,j]);y,q=sample(z[f'{a}_{s}'][:,j]);bs.append(x-y);pt.append(p-q)
                for s,d,p in zip(['0','1','2','avg3'],[*bs,np.mean(bs,axis=0)],[*pt,np.mean(pt,axis=0)]):
                    for k,stat in enumerate(('mean','worst')):
                        r=archived.loc[g,a,s,METRICS[j],stat]
                        close([n,p[k],*np.quantile(d[k],[.025,.975])],[r.mothers,r.delta,r.lo,r.hi],'V5 bootstrap pointwise')
                        if k==0 and s=='avg3' and a in ('M4','S1') and j<3:
                            sd=d[k].std();studentized.append(abs(d[k]-p[k])/sd);records.append((p[k],sd,r))
    cutoff=np.quantile(np.max(studentized,axis=0),.95)
    for p,sd,r in records:
        close([p-cutoff*sd,p+cutoff*sd],[r.simul_lo,r.simul_hi],'V5 bootstrap simultaneous')
    require(len(records)==18,'V5 simultaneous contrast count')

def risk(z,role):
    cert=df(Q,'reliability_certificate').query('panel==@role').set_index(['seed','family','indicator','threshold_pct'])
    cov=df(Q,'risk_coverage').query('panel==@role').set_index(['seed','family','rule','requested'])
    cs=js(Q/'calibration.json')
    for s in SEEDS:
        x=z[f'features_{s}'];v=cs[str(s)];truth=z[f'M5_{s}'][:,2]
        score=np.exp(v['inter']+((np.log(np.maximum(x,1e-14))-v['mu'])/v['sd'])@v['beta'])
        close(score,z[f'risk_{s}'],'V5 reconstructed risk scores')
        for g in ('all_states',*G):
            mask=np.ones(len(x),bool) if g=='all_states' else z['group']==g
            y=truth[mask];f=x[mask];sf=score[mask]
            for name,sc in zip(('calibrated','forward_residual','adjoint_residual','dual_gap'),(sf,*f[:,:3].T)):
                rho=spearmanr(y,sc).statistic
                for k in (2,3):
                    r=cert.loc[s,g,name,k];pos=y>k;n=int(pos.sum())
                    auc=roc_auc_score(pos,sc) if 0<n<len(y) else np.nan
                    ap=average_precision_score(pos,sc) if 0<n<len(y) else np.nan
                    close([len(y),n,n/len(y),rho,auc,ap],[r.n,r.positive,r.prevalence,r.spearman,r.auroc,r.auprc],'V5 discrimination')
            for (seed,fam,kind,c),r in cov.iterrows():
                if seed!=s or fam!=g:continue
                j=np.argsort(sf,kind='stable')[:int(np.ceil(c*len(y)))] if kind=='cohort_rank' else np.flatnonzero(sf<=v['thresholds'][str(c)])
                u=y[j]
                close([len(y),len(j),len(j)/len(y),u.mean() if len(u) else np.nan,u.max() if len(u) else np.nan,
                       np.sum(u>2),np.sum(u>3),y.max()],
                      [r.n,r.kept,r.coverage,r.retained_mean,r.retained_worst,r.retained_over2,r.retained_over3,r.unfiltered_worst],
                      'V5 risk coverage')
        if role=='fresh':
            worst=int(np.argmax(truth))
            require(z['group'][worst]=='asymmetric','V5 location of failed extreme')
            require((z['gap'][z['group']=='asymmetric']<=z['gap'][worst]).mean()<.05,'V5 extreme gap in lowest asymmetric ventile')
            r=cov.loc[s,'all_states','cohort_rank',.95];d=cov.loc[s,'all_states','locked_dev_threshold',.95]
            close([r.retained_worst,d.retained_worst],[truth[worst]]*2,'V5 unrejected extreme')

def calibration():
    frozen=js(Q/'calibration.json')
    for s in SEEDS:
        with np.load(Q/f'dev_features_{s}.npz',allow_pickle=False) as d:
            require(d['x'].shape==(1456,11),'V5 dev feature shape')
            x=np.log(np.maximum(d['x'],1e-14));y=np.log(np.maximum(d['power'],.001))
            _,iv,n=np.unique(d['center'],return_inverse=True,return_counts=True);w=1/n[iv];w/=w.sum()
            mu=np.average(x,axis=0,weights=w)
            sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w)).clip(1e-6)
            inter=np.average(y,weights=w);z=(x-mu)/sd
            zw=z*np.sqrt(w[:,None]);b=np.linalg.solve(zw.T@zw+.035*np.eye(z.shape[1]),zw.T@(np.sqrt(w)*(y-inter)))
            c=frozen[str(s)]
            for k,v in [('mu',mu),('sd',sd),('beta',b),('inter',inter),('dev_n',len(y))]:close(v,c[k],'V5 development calibration')
            for k,v in c['thresholds'].items():close(np.quantile(np.exp(inter+z@b),float(k)),v,'V5 locked thresholds')
    a=df(Q,'scipy_residual_check')
    require(len(a)==12 and a.abs_defect.between(0,1e-11,inclusive='left').all(),'V5 archived independent residual check')

def latency(z):
    cpu=df(Q,'cpu_samples');gpu=df(Q,'gpu_samples')
    expect=df(Q,'cuda_graph_latency').set_index(['family','arm','engine','seed'])
    rng=np.random.default_rng(63219)
    for g in G:
        c=cpu[cpu.family==g];idx=np.flatnonzero((z['group']==g)&((z['state']==0) if g=='ordinary' else True))
        ids=rng.choice(idx,size=240,replace=len(idx)<240)
        require(len(c)==208 and np.array_equal(ids[32:],c.material),'V5 frozen timing material order')
        xy=np.quantile(c.ms,[.5,.95]);require(c.ms.gt(0).all(),'V5 valid CPU samples')
        for (a,e,s),v in gpu[gpu.family==g].groupby(['arm','engine','seed']):
            require(v.ms.gt(0).all() and np.array_equal(c.material,v.material),'V5 aligned GPU samples')
            val=np.quantile(v.ms,[.5,.95]);r=expect.loc[g,a,e,s]
            close([len(v),*val,*xy,*(xy/val)],[r.n,r.p50,r.p95,r.cpu_p50,r.cpu_p95,r.speedup_p50,r.speedup_p95],'V5 latency quantiles and ratios')
        r=expect.loc[g,'CPU_FOM','scipy_splu_arpack',-1]
        close([len(c),*xy,*xy,1,1],[r.n,r.p50,r.p95,r.cpu_p50,r.cpu_p95,r.speedup_p50,r.speedup_p95],'V5 latency quantiles and ratios')
    require(len(cpu)==js(Q/'cpu_audit.json')['n']==624 and len(gpu)==len(cpu)*3*9 and len(expect)==84,'V5 sample totals')
    j=js(Q/'gpu_audit.json');lock=js(Q/'timing_lock.json')
    require(j['polls']==len(j['foreign']) and not any(j['foreign']) and lock['released'] is True,'V5 recorded monitoring and lock release')
    require(j['comparisons']==240*len(G)*3*4 and j['max_abs']<1e-5,'V5 archived eager equivalence')

def selection_and_nominal():
    pick=js(Q/'pilot_decision.json');frozen=js(Q/'freeze.json');z=data('canonical')
    c=df(Q,'canonical_iaea_11a2')
    for a in V5_ARMS:
        for s in SEEDS:
            v=z[f'{a}_{s}'][0];r=c.query('arm==@a and seed==@s').iloc[0]
            close(v,[r[k] for k in METRICS],'V5 nominal scores')
            close(1e5*abs(v[13:15]-v[15]),[r.dual,r.balance],'V5 nominal discrete k')
    ranks=[min(tuple(js(Q/f'pilot_{i}.json')['history'][0][a]['rank']) for a in ('ema','raw')) for i in SEEDS]
    close(ranks,pick['ranks'],'V5 pilot selection')
    require(pick['mode']==min(SEEDS,key=lambda i:ranks[i]),'V5 selected pilot')
    for s in SEEDS:
        t=js(Q/f'train_{s}.json');items=[(tuple(h[a]['rank']),h['step'],a) for h in t['history'] for a in ('ema','raw')]
        best=min(items)
        require(t['updates']==48000 and t['mode']==pick['mode'] and best[1]==t['chosen_step']==frozen['selected'][str(s)] and best[2]==t['chosen_state'],'V5 frozen primary checkpoints')
        require(any(x['step']==24000 for x in t['history']) and f'M5_24k_{s}.pt' in frozen['sha'],'V5 exact 24k endpoint')

def run_v5():
    CHECK.clear()
    seals={}  # Package payload hashes checked before this call.
    for panel,reference in [('fresh',Q/'panel_index.npz'),('history_vs',L/'panel_index.npz'),('history_sign',S/'panel_index.npz')]:
        z=data(panel)
        with np.load(reference,allow_pickle=False) as d:
            for k in ('group','center','state','gap'):require(np.array_equal(z[k],d[k]),'V5 panel alignment')
        field_results(z,panel);risk(z,panel)
        if panel=='fresh':
            j=js(Q/'blind_manifest.json')
            require(len(z['state'])==len(j['material_keys']) and len(set(z['center']))==len(j['center_keys']),'V5 fresh blind sizes')
            bootstrap(z);latency(z)
    calibration();selection_and_nominal()
    return dict(checks=dict(CHECK),asserted_items=sum(CHECK.values()),manifests=seals,
                manifest_hash_entries=sum(v['entries'] for v in seals.values()),
                raw_inputs={name:sha(Q/name) for name in FILES})
