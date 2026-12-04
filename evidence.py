"""Read-only source adapter. No archived module imports, GPU calls or pickle loads."""
from pathlib import Path
from functools import lru_cache
import json,hashlib,csv
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=OUT/'data'
L,S,V,H=[ROOT/x for x in ('NRMO_EQ34_VS_STANDARD_FNO','NRMO_EQ34_SIGN_CLOSURE','THERMAL_EQUILIBRIUM_FNO_V3','THERMAL_EQUILIBRIUM_FNO_V4_HEAD2HEAD')]
ARMS=['M0_VanillaFNO','M1_UFNO','M2_NoPhase_Periodic','M3_NoHarmonic_NoZ2','M4_FullNewOp','S1_Pretrained_Reference']
G=['ordinary','hard','asymmetric']
F=['F0','F1','F2','F3','F3R']
NAMES=['fig1_architecture','fig2_linear34_head2head_ablation','fig3_projection_sufficiency_necessity','fig4_nonlinear68_m1_comparison','fig5_pareto_m1_rom_m2','fig6_m2_rebased_anderson']
NAMES.append('fig7_v5_deployment_and_risk')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(p.read_bytes())
@lru_cache(None)
def df(d,f):return pd.read_csv(d/(f+'.csv'),encoding='utf-8-sig')
def select(d,f,**kw):
    a=df(d,f)
    for k,v in kw.items():a=a[a[k].isin(v if isinstance(v,(tuple,list)) else [v])]
    if not len(a):raise ValueError((f,kw))
    return a
def lin(i):return select(L,'blind_summary',arm=ARMS[i])
def hot(a,group='overall',suffix=''):
    return select(H,'m1_head2head_gates',split='blind',group=group,tag=[f'{a}_{s}{suffix}' for s in range(3)])
def solver(a,sch='RebasedAdapt'):
    tags=[a+':'+sch] if a[0]=='B' else [f'{a}_{s}:{sch}' for s in range(3)]
    return select(H,'m2_picard_rebased_speedup',split='blind',group='overall',tag=tags)
def ci(a,b):
    d=select(H,'paired_bootstrap_ci',split='blind',group='overall',stat='mean',metric='power')
    return d[d.candidate.str.match('^'+a+r'_\d$') & d.reference.str.match('^'+b+r'_\d$')]
def forest():
    x=select(L,'paired_bootstrap_ci',seed='avg3',metric=['flux','adjoint','power'],stat='mean')
    x=x.dropna(subset=['simul_lo','simul_hi'])
    assert len(x)==36 and set(x.family)==set(G)
    return x
def span(v,k=2):
    v=np.asarray(v,float);lo,hi=v.min(),v.max()
    return format(lo,f'.{k}f') if lo==hi else f'{lo:.{k}f}–{hi:.{k}f}'
def verify():
    expected=['0ac744d8d99dc51d559360fd9ccb6d72f0b2f74b6d5d0f1ac4c170e3fd7ada5b','44e1758bca121d808c0b56a3d96cc7c9661dc752237d33b91d64d6f3d5e28a01','9e51cb92240b6f9605ade653ccc47331175bff9601eaef92dba4514c839d21a9','7e346da06e58dc2a222e3166b492fd9c900eedb9c9ba2906b892b2c086c92a54']
    verified={}
    for d,exp in zip((L,S,V,H),expected):
        assert sha(d/'release.json')==exp
        for fn in ('release.json','weights_lock.json','freeze.json','protocol.json'):
            p=d/fn
            if not p.exists():continue
            a=js(p)
            entries=a.get('hashes',a.get('sha',a.get('files',a.get('source',a if fn=='release.json' else {}))))
            entries=dict(entries)
            if fn=='protocol.json' and d==L:entries.update({'../'+S.name+'/'+k+'.npz':a[k] for k in ('train','dev')},**{'assets.npz':a['assets']});entries.update({f'idx_{s}.npy':v for s,v in a['idx'].items()})
            if fn=='protocol.json' and d==S:entries.update({k+'.npz':v for k,v in a['data'].items()})
            for k,v in entries.items():assert sha(d/k)==v,(d,k)
            verified[str(p.relative_to(ROOT))]=dict(sha256=sha(p),entries=len(entries))
    from v5_evidence import verify_v5
    return {**verified,**verify_v5()}

def registry():
    data={}
    def put(k,value,src,rule):
        data[k]=dict(value=str(value),source=src,rule=rule)
    def l(k,v,r):put(k,v,L.name+'/blind_summary.csv',r)
    def h(k,v,r):put(k,v,H.name+'/m1_head2head_gates.csv',r)
    for i,a in enumerate(ARMS[:4]):
        for m in ('flux','adjoint','power'):
            c=m+'_mean';l(f'gain{i}{m}',f'{100*(1-lin(4)[c].mean()/lin(i)[c].mean()):.1f}',f'100*(1-equal mean M4/{a}), {c}; nine family-seed cells')
        p=forest();put(f'win{i}',sum(p[p.control==a].simul_hi<0),L.name+'/paired_bootstrap_ci.csv',f'{a}, avg3, primary mean, simultaneous upper limit <0')
    for i,a in enumerate(ARMS):
        l('lg'+str(i),int(lin(i).strict.sum()),a+'; sum strict across seed and family')
    for a in F:
        for k,c in [('flux','u_mean'),('pw','power_mean'),('ms','ms_p50')]:
            h(a+k,span(hot(a)[c],3 if k!='ms' else 2),f'{a}, blind overall; min-max seeds {c}')
        for k,c in [('dual','kbili_worst'),('bal','kbal_worst'),('local','worst_cell_power_worst')]:
            h(a+k,f'{hot(a)[c].max():.2f}',f'{a}, blind overall max seeds {c}')
        for k in ('basic','stretch'):
            h(a+k,int(sum(hot(a,g)[k].sum() for g in ('ordinary','hard','asym','power'))),f'{a}, sum {k} over 4 families and 3 seeds')
    for b in F[:3]:
        arr=pd.concat([ci(a,b) for a in ('F3','F3R')]);assert len(arr)==6 and (arr.ci025>0).all()
        put('hotgain'+b,span(arr.reduction_pct,1),H.name+'/paired_bootstrap_ci.csv',b+' vs F3/F3R; blind overall mean power, seed-matched percent reduction envelope')
    s=solver('F3')
    for k,c,n in [('p50','ms_p50',2),('p95','ms_p95',2),('outer','outer_mean',2),('total','B1_over_method_ms_total',2),('tail','B1_over_method_ms_p95',2),('b1median','B1_over_method_ms_p50',2),('b2median','B2_over_method_ms_p50',2)]:
        put(k,span(s[c],n),H.name+'/m2_picard_rebased_speedup.csv','F3 RebasedAdapt blind overall range '+c)
    can=select(H,'canonical_iaea_hfp',tag='F3_2').iloc[0]
    for k,c in [('nomdual','kbili_worst'),('nombal','kbal_worst'),('nomref','k_reference')]:
        put(k,f'{can[c]:.{8 if k=="nomref" else 2}f}',H.name+'/canonical_iaea_hfp.csv','F3_2; '+c)
    put('repnom',f"{select(H,'canonical_iaea_hfp',tag=[f'F3R_{s}' for s in range(3)]).kbal_worst.max():.2f}",H.name+'/canonical_iaea_hfp.csv','max balance error of three replays')
    h('rawbal',f"{hot('F3',suffix='_RawNoProj').kbal_worst.max():.1f}",'blind overall F3 RawNoProj; max kbal_worst')
    can=select(L,'canonical_iaea_11a2',arm=ARMS[4]).iloc[0]
    for k,c,dp in [('coldref','reference_discrete',10),('venture','venture_34',5),('extrap','venture_extrapolated',5)]:
        put(k,f'{can[c]:.{dp}f}',L.name+'/canonical_iaea_11a2.csv',c)
    for i in (0,1,4):l('eq'+str(i),f'{lin(i).eq_worst.max():.3g}',ARMS[i]+'; max eq_worst')
    for i in (0,1):
        v=[100*(1-lin(4)[k].max()/lin(i)[k].max()) for k in ('current_f_mean','current_a_mean')]
        l('current'+str(i),span(v,1),ARMS[i]+'; reduction vs M4 in max family-seed mean physical face currents, forward and adjoint')
    for key,r in [('steps','steps'),('batch','batch')]:put(key,js(L/'protocol.json')[r],L.name+'/protocol.json',r)
    for k in ('states','mothers'):put('train'+k,js(V/'train_data.json')[k],V.name+'/train_data.json',k)
    put('mothers',len(js(L/'blind_manifest.json')['center_keys']),L.name+'/blind_manifest.json','len(center_keys)')
    with np.load(L/'panel_index.npz') as d:put('states',len(d['state']),L.name+'/blind_test.npz','len(k)')
    h('thermalstates',int(hot('F3').n.iloc[0]),'blind overall, n');h('thermalmothers',int(hot('F3').mothers.iloc[0]),'blind overall, mothers')
    put('resmax',f'{s.fine_residual_max.max():.4g}',H.name+'/m2_picard_rebased_speedup.csv','F3 RebasedAdapt max fine_residual_max')
    for i in (0,1):
        frag=select(L,'blind_summary',arm=ARMS[i]+'_PostProj')
        l('lpost'+str(i),int(frag.strict.sum()),ARMS[i]+' PostProj; strict count')
        h('hpost'+str(i),int(sum(hot(F[i],g,'_PostProj').basic.sum() for g in ('ordinary','hard','asym','power'))),F[i]+' PostProj; basic count')
    for rank in (128,192):
        rr=select(H,'rom_pareto',split='blind',group='overall',tag=f'R{rank}').iloc[0]
        put('rom'+str(rank),span(rr.ms_p50/hot('F3').ms_p50,1),H.name+'/rom_pareto.csv; '+H.name+'/m1_head2head_gates.csv',f'R{rank} P50 / each F3 P50, blind overall')
    for a in ('B1','B2','F0','F1'):
        put('steps'+a,span(solver(a).outer_mean,2),H.name+'/m2_picard_rebased_speedup.csv',a+' RebasedAdapt blind overall mean outer range')
    for k in ('device','cpu'):
        put(k,js(H/'freeze.json')[k],H.name+'/freeze.json',k+' recorded for the thermal experiment')
    from v5_evidence import claims as v5_claims
    return {**data,**v5_claims()}
