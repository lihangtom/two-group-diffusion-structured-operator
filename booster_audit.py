"""Recompute frozen booster summaries on CPU; never import training or solver code."""
import json
import re
from collections import Counter
from booster_evidence import *

def run_booster():
    seal='Payload checked by public package SHA256 manifest';checks=Counter()
    def test(ok,k):
        assert ok,k
        checks[k]+=1
    def near(a,b,k,atol=2e-8):
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=atol,equal_nan=True,err_msg=k)
        checks[k]+=np.size(a)

    bm=js(B/'blind_manifest.json');init=csv('b1_initialization_audit.csv')
    keys=set(bm['material_keys']);cent=set(bm['center_keys'])
    test(len(keys)==1584 and len(cent)==528 and cent<=keys,'B1 blind sizes')
    for f in bm['excluded']:
        t=js(ROOT/f)
        test(not keys.intersection(t['material_keys']) and not keys.intersection(t['center_keys']),'B1 material exclusion')
    freeze=js(B/'freeze.json');protocol=js(B/'protocol.json')
    for a in ARMS:
        for s in range(3):
            n=f'{a}_{s}';j=js(B/(n+'.json'))
            old=one(pd.read_csv(ROOT/'NRMO_EQ34_VS_STANDARD_FNO/training_audit.csv'),arm='M4_FullNewOp',seed=s)
            got=one(init,arm=a,seed=s)
            test(j['params']==673800 and j['steps']==protocol['steps'] and len(j['candidates'])==8
                 and freeze['selected'][n]==j['pick']==min(j['candidates'],key=lambda x:x['rank'])['step']
                 and j['idx']==got.index_sha==old.schedule==protocol['idx'][str(s)]
                 and got.initial_params_sha==old.init_hash and j['sha']==freeze['sha'][n+'.pt'],'B1 training locks')
    names=['flux','adjoint','power','face_f','face_a','dual','balance','component','component_peak','opp','opp_true',
           'closure','eq','k_pred','bal_pred','k_ref','current_f','current_a']
    bs=csv('b1_paired_bootstrap.csv').set_index(['family','arm','seed','metric'])
    np_rng=np.random.default_rng(878121);family_ci=[];macro={}
    with np.load(B/'b1_scores.npz') as z,np.load(B/'panel_index.npz') as dd:
        c,g,t=z['center'],z['group'],z['state']
        for name in ('center','group','state','gap'):test(np.array_equal(z[name],dd[name]),'B1 score alignment')
        ixmap={(p,v):i for i,(p,v) in enumerate(zip(c,t))}
        drift=csv('a0_drift.csv').query("role=='fresh'")
        for s in range(3):
            for k in (0,1,2,5,6):
                a,d=z[f'A0_full_{s}'][:,k],z[f'Frozen_M4_{s}'][:,k]
                row=one(drift,seed=s,metric=names[k])
                near([a.mean(),d.mean(),abs(a-d).max()],[row.new_mean,row.old_mean,row.max_abs_case_difference],'B1 A0 drift')
        for f in GROUPS:
            ix=np.flatnonzero((g==f)&((t==0) if f=='ordinary' else True));ids=np.unique(c[ix])
            cluster=np.stack([ix[c[ix]==v] for v in ids]);lo=[ixmap[v,-1] for v in ids];hi=[ixmap[v,1] for v in ids]
            w=np_rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000)/len(ids)
            for arm in (*ARMS,*(f'Frozen_M{i}' for i in range(5))):
                diffs=[]
                for s in range(3):
                    a=z[f'{arm}_{s}'];v=a[ix];r=one(b1(arm),seed=s,family=f)
                    for k,n in enumerate(names):
                        if k in (9,10,13,14,15):continue
                        y=v[:,k];near([y.mean(),np.quantile(y,.95),y.max()],[r[n+'_mean'],r[n+'_p95'],r[n+'_worst']],'B1 score statistics')
                    true=a[hi,10]-a[lo,10];pred=a[hi,9]-a[lo,9];ok=abs(true)>1e-9;hits=np.sum(true[ok]*pred[ok]>0)
                    ratio=max(max(r[k+'_mean'],r[k+'_worst']/5) for k in ('flux','adjoint','power'))
                    ratio=max(ratio,*(max(r[k+'_mean']/25,r[k+'_worst']/100) for k in ('dual','balance')))
                    test(r.strict==(ratio<1 and ok.sum()>0 and hits==ok.sum()) and r.numeric==(ratio<1),'B1 gates')
                    near([hits,ok.sum(),len(ix),len(ids),ratio],[r.hits,r.defined,r.n,r.mothers,r.ratio],'B1 scores denominators')
                    if arm in ARMS[1:]:diffs.append((a-z[f'A0_full_{s}'])[cluster].mean(1)[:,[0,1,2,16,17,3,4]])
                if diffs:
                    for s,v in zip(('0','1','2','avg3'),[*diffs,np.mean(diffs,0)]):
                        p=v.mean(0);rep=w@v
                        for k,n in enumerate(('flux','adjoint','power','current_f','current_a','face_f','face_a')):
                            row=bs.loc[f,arm,s,n]
                            near([p[k],*np.quantile(rep[:,k],[.025,.975])],[row.delta_pp,row.lo,row.hi],'B1 family pointwise intervals')
                            if s=='avg3':
                                macro.setdefault((arm,n),[]).append((p[k],rep[:,k]))
                                if k<5:family_ci.append((p[k],rep[:,k],row))
    def intervals(items,group):
        p=np.array([x for x,_,_ in items]);u=np.array([x for _,x,_ in items]);sd=u.std(axis=1,ddof=1)
        q=np.quantile(np.abs((u-p[:,None])/np.maximum(sd[:,None],1e-15)).max(0),.95)
        for i,(_,_,r) in enumerate(items):near([p[i]-q*sd[i],p[i]+q*sd[i]],[r.sim_lo,r.sim_hi],group)
    intervals(family_ci,'B1 simultaneous family CIs')
    mc=[];rank=[]
    for (a,k),v in macro.items():
        p=np.mean([x for x,_ in v]);u=np.mean([z for _,z in v],0);r=bs.loc['macro',a,'avg3',k]
        near([p,*np.quantile(u,[.025,.975])],[r.delta_pp,r.lo,r.hi],'B1 macro pointwise');
        if k not in ('face_f','face_a'):mc.append((p,u,r))
    intervals(mc,'B1 simultaneous macro CIs')
    for a in ARMS[1:]:
        v=[v for k in ('flux','adjoint','power') for v in macro[a,k]]
        p=np.mean([x for x,_ in v]);u=np.mean([z for _,z in v],0);r=one(csv('module_rank.csv'),arm=a)
        near([p,*np.quantile(u,[.025,.975])],[r.three_field_increment_pp,r.lo,r.hi],'B1 rank pointwise')
        rank.append((p,u,r))
    intervals(rank,'B1 simultaneous 3-field CIs')
    pairs=[]
    for i,(x,v,d) in enumerate(rank):
        for y,w,r in rank[i+1:]:
            q=one(csv('rank_contrasts.csv'),left=d.arm,right=r.arm)
            near(x-y,q.delta_pp,'B1 rank contrast')
            pairs.append((x-y,v-w,q))
    intervals(pairs,'B1 paired rank CIs')

    raw=csv('linear_single_raw.csv');v0=raw.query("method=='M5'");by=v0.case.tolist()
    test(len(set(by))==144 and v0.family.value_counts().eq(48).all(),'B2a singleton cases')
    for k,g in raw.groupby('method'):
        r=lin(k)
        test(g.case.tolist()==by,'B2a singleton alignment')
        near([len(g),*np.quantile(g.ms,[.5,.95]),g.ms.sum()],[r.n,r.p50,r.p95,r.total],'B2a singleton timing')
        for q in ('graph_ms','lu','backsolves','steps','mv','fallback','res_f','res_a'):
            z=g[q].dropna()
            if len(z):near([z.mean(),z.max()],[r[q+'_mean'],r[q+'_max']],'B2a solver work/residuals')
        if k!='M5':test(g[['res_f','res_a']].lt(1e-7).all().all() and g.k_error_pcm.lt(.01).all(),'B2a strict numerical agreement')
    with np.load(ROOT/'NRMO_EQ34_OPTIMIZED_V5/fresh_scores.npz') as z:
        arr=z['M5_0'][by];near(v0.k_error_pcm,arr[:,5],'B2a screening score alignment',atol=1e-5)
    for k,j in zip(('forward_pct','adjoint_pct','power_pct','bili_pcm','balance_pcm'),(0,1,2,5,6)):
        y=arr[:,j];d=one(csv('linear_screening_accuracy.csv'),metric=k)
        near([len(y),y.mean(),np.quantile(y,.95),y.max()],[d.n,d['mean'],d.p95,d.worst],'B2a screening accuracy')
    for r in csv('b2_linear_batch_throughput.csv').itertuples():
        near(1000/r.ms_per_case,r.cases_per_second,'B2a batch reciprocal')
        test(r.n==1584 and r.padding==((-r.n)%r.batch if r.method=='M5' else 0)
             and 0<r.batch_p50<=r.batch_p95,'B2a effective cases and padding')
    # The release contains batch aggregates, not individual batch durations.
    tnames=('b2_thermal_rebase_isolation.csv','b2_thermal_jfnk.csv')
    raw=pd.concat([csv(f) for f in tnames],ignore_index=True)
    refs=ROOT/'THERMAL_EQUILIBRIUM_FNO_V4_HEAD2HEAD'
    with np.load(refs/'blind_in_index.npz') as d:ids=d['fam'].copy()
    test(len(raw)==2720 and len(ids)==136,'B2b complete solver panel')
    for (a,m),g in raw.groupby(['start','method']):
        d=thermal(a,m);ok=g[g.success]
        test(sorted(g.case.tolist())==list(range(len(ids))),'B2b case alignment')
        near([len(ok),len(g)-len(ok),*np.quantile(g.ms,[.5,.95]),g.ms.sum()/1000],
             [d.success,d.fail,d.p50,d.p95,d.total_s],'B2b latency and success')
        near([ok.res.max(),ok.error_k_pcm.max(),ok.dk_pcm.max()],
             [d.worst_converged_res,d.worst_converged_k_pcm,d.worst_converged_dk],'B2b strict diagnostics')
        test(ok.res.lt(1e-7).all() and ok.dk_pcm.lt(.05).all(),'B2b strict acceptance')
        for k in ('outer','lu','solves','mv','adj_mv','restarts','jv','gmres_iter','line_backtrack','graph_ms','h2d_ms','d2h_ms'):
            near(g[k].mean(),d[k+'_mean'],'B2b work')
    j=raw.query("method=='JFNK'");bad=j[~j.success]
    test(len(bad)==10 and set(bad.start)=={'B2'} and bad.error.str.contains('Newton line search exhausted').all(),'B2b JFNK failures')
    test(j[j.start.str.startswith('F3_')].success.all() and j[j.start.str.startswith('F3_')].line_backtrack.eq(0).all(),'B2b warm JFNK no backtracking')
    rr=np.random.default_rng(15966)
    for a,g in raw.groupby('start'):
        u=g[g.method=='AdaptNoRebase'].sort_values('case');v=g[g.method=='RebasedAdapt'].sort_values('case')
        test(u.success.all() and v.success.all(),'B2b paired rebase success')
        d=one(csv('rebase_paired.csv'),start=a);delta=v.ms.values-u.ms.values
        ms=np.unique(ids);groups=ids[None,:]==ms[:,None];w=rr.multinomial(len(ms),np.full(len(ms),1/len(ms)),size=5000)
        z=(w@(groups@delta))/(w@groups.sum(1))
        near([len(delta),len(ms),delta.mean(),u.ms.median()/v.ms.median(),u.ms.sum()/v.ms.sum(),
              *np.quantile(z,[.025,.975]),v.outer.mean()-u.outer.mean()],
             [d.valid_pairs,d.mothers,d.paired_mean_ms,d.p50_ratio,d.total_ratio,d.lo,d.hi,d.mean_outer_difference],'B2b paired rebasing')
        test(d.hi<0,'B2b negative paired upper limits')

    for fname in tnames:
        u=csv('timing_first_pass/'+fname);v=csv(fname)
        together=u.merge(v,on=['case','start','method'],suffixes=('_x','_y'),validate='one_to_one')
        test(len(together)==len(v)==len(u),'B2b monitor replay case completeness')
        for (a,m),g in together.groupby(['start','method']):
            d=one(csv('observer_comparison.csv'),start=a,method=m)
            near([np.median(g.ms_x),np.median(g.ms_y),np.quantile(g.ms_x,.95),np.quantile(g.ms_y,.95),
                  g.ms_x.sum()/1000,g.ms_y.sum()/1000,(g.success_x!=g.success_y).sum(),(g.outer_x!=g.outer_y).sum()],
                 [d.first_p50,d.confirm_p50,d.first_p95,d.confirm_p95,d.first_total_s,d.confirm_total_s,
                  d.success_disagreements,d.outer_disagreements],'B2b observer retest')
    # Private monitoring logs remain outside the public package.
    ca=js(B/'cpu_audit.json')
    test(ca['pid_cpu_times'] and not ca['discarded'],'archived confirmation monitor summary')
    
    d=csv('b2_nominal_decomposition.csv')
    loss=['fast_abs_pcm','thermal_abs_pcm','scatter_out_pcm','scatter_in_pcm','radial_pcm','axial_pcm']
    test(len(d)==48 and not d.duplicated(['arm','seed','exact_hot','exact_fast','exact_thermal']).any(),'B2c swap grid')
    near(d[loss].sum(axis=1)+d.production_pcm+d.reference_storage_pcm,d.balance_pcm,'B2c conservation decomposition')
    near(d.scatter_out_pcm+d.scatter_in_pcm,np.zeros(len(d)),'B2c scattering cancellation')
    weak_ref=d.query('exact_hot==1 and exact_fast==1 and exact_thermal==1')[['arm','seed','bilinear_pcm']]
    same_left=d.merge(weak_ref,on=['arm','seed'],suffixes=('','_reference'),validate='many_to_one')
    near(same_left.bili_numerator_pcm+same_left.bili_denominator_pcm+same_left.bilinear_pcm_reference,
         same_left.bilinear_pcm,'B2c weak quotient cancellation')
    spatial=csv('b2_nominal_assembly_terms.csv')
    shape=csv('b2_nominal_shape_amplitude.csv')
    for (a,s),v in spatial.groupby(['arm','seed']):
        r=one(d,arm=a,seed=s,exact_hot=0,exact_fast=0,exact_thermal=0)
        near(v[['fast_abs','thermal_abs','radial','axial']].sum(),r[['fast_abs_pcm','thermal_abs_pcm','radial_pcm','axial_pcm']].astype(float),'B2c assembly decomposition')
        for j in (1,2):
            for h in (0,1):
                z=one(shape,arm=a,seed=s,swap='whole_field',group=j,exact_hot=h)
                q=one(d,arm=a,seed=s,exact_hot=h,exact_fast=int(j==1),exact_thermal=int(j==2))
                near([z.balance_pcm,z.bilinear_pcm],[q.balance_pcm,q.bilinear_pcm],'B2c whole group independent calculation')
    test(abs(nrow(1).balance_pcm-nrow().balance_pcm)<1,'B2c coefficient-only change below one pcm')
    return dict(manifest=seal,checks=dict(checks),checked_items=sum(checks.values()),
                batch_limit='Only frozen aggregates were saved for throughput: reciprocal and denominator verified, not reconstructed batch quantiles.',
                nominal_limit='Frozen signed summands and swap cross-checks verified; no model rerun.')
