"""Read-only provenance and table generation for the sealed B1/B2 booster."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from evidence import ROOT,js,sha,span

B=ROOT/'JCP_BOOSTER_B1_B2_202612'
PIN='cdffbd731d19b489bdfd2b83e5ca9faa6f3573e94291898b77d913ecd88e65d9'
ARMS=('A0_full','A1_no_face','A2_uniform_rms','A3_no_phys_loss','A4_const_env')
GROUPS=('ordinary','hard','asymmetric')
FIGS={'fig8_b1_ablation':'fig_b1_ablation','fig9_b2_solvers':'fig_b2_solvers',
      'fig10_b2_nominal_decomp':'fig_b2_nominal_decomp'}
TABLES_NEW=('b1_ablation','b2_linear','b2_thermal')
TIMING=('b2_linear_solvers.csv','b2_linear_batch_throughput.csv','linear_single_raw.csv',
        'b2_thermal_rebase_isolation.csv','b2_thermal_jfnk.csv')

@lru_cache(None)
def csv(n):return pd.read_csv(B/n,encoding='utf-8-sig')
def one(d,**cond):
    for k,v in cond.items():d=d[d[k]==v]
    assert len(d)==1,cond
    return d.iloc[0]

def verify_booster():
    p=B/'release.json';assert sha(p)==PIN
    seal=js(p);frozen=js(B/'freeze.json');proto=js(B/'protocol.json');blind=js(B/'blind_manifest.json');opened=js(B/'opened.json')
    def verify(d,m):
        for k,h in m.items():
            p=(d/k).resolve()
            assert p.is_relative_to(ROOT.resolve()) and p.is_file() and sha(p)==h,(k,p)
    verify(B,seal['sha']);verify(B,frozen['sha']);verify(ROOT,blind['excluded'])
    assert proto['parents']==seal['parents']
    for n,v in seal['parents'].items():
        if n=='roadmap':
            assert sha(Path(__file__).with_name('round10_roadmap_snapshot.md'))==v
            continue
        p=ROOT/n/'release.json';d=js(p)
        assert sha(p)==v['release'] and len(d.get('sha',d))==v['n']
    assert frozen['protocol']==sha(B/'protocol.json') and blind['sha']==sha(B/'blind_test.npz')
    assert opened['freeze']==blind['freeze']==sha(B/'freeze.json') and opened['blind']==sha(B/'blind_manifest.json')
    for k in TIMING:
        assert sha(B/k)==sha(B/'timing_confirmation'/k)
        assert 'timing_first_pass/'+k in seal['sha']
    return dict(release=PIN,release_files=len(seal['sha']),frozen_paths=len(frozen['sha']),
                exclusions=len(blind['excluded']),parents=seal['parents'],all_csv_json=sum(Path(k).suffix in ('.csv','.json','.jsonl') for k in seal['sha']))

def b1(a):return csv('b1_ablation_summary.csv').query("panel=='fresh' and arm==@a")
def lin(a):return one(csv('b2_linear_solvers.csv'),method=a)
def thermal(a,m):return one(csv('thermal_solver_summary.csv'),start=a,method=m)
def warm(m):return csv('thermal_solver_summary.csv').query("start.str.startswith('F3_') and method==@m",engine='python').sort_values('start')
def batch(a):return csv('b2_linear_batch_throughput.csv').query('method==@a').sort_values('batch')
def nom(d):return d.query("arm=='F3' and seed==2")
def nrow(h=0,f=0,t=0):
    return one(nom(csv('b2_nominal_decomposition.csv')),exact_hot=h,exact_fast=f,exact_thermal=t)
def pm(x,n=3):return f'{x:+.{n}f}'
def rng(x,n=3):return span(np.asarray(x),n)
def slash(x,n=3):return ' / '.join(f'{a:.{n}f}' for a in x)
def summary_tables():
    b=csv('module_rank.csv').set_index('arm')
    rows=[]
    for a,lab in zip(ARMS,('A0 full','A1 no face','A2 uniform RMS','A3 no physics loss','A4 constant envelope')):
        d=b1(a)
        ci='Reference' if a==ARMS[0] else f'{pm(b.loc[a].three_field_increment_pp)} [{pm(b.loc[a].sim_lo)}, {pm(b.loc[a].sim_hi)}]'
        rows.append([lab,ci,slash(d[['current_f_mean','current_a_mean']].mean()),f'{d.power_worst.max():.3f}',
                     f'{d.dual_worst.max():.3f}',f'{d.strict.sum()}/9'])
    out={'b1_ablation':(['Arm','Three-field change (pp)','Face current F / A (%)','Worst power (%)','Worst bilinear (pcm)','Strict'],rows)}
    arms=[('M5','M5 screening'),('ordered','Ordered Arnoldi'),('splu_arpack','Sparse LU + Arnoldi'),('rqi_M5','RQI, M5 start'),('rqi_cold','RQI, uniform start')]
    rows=[]
    for a,lab in arms:
        d=lin(a); strict=a!='M5'
        rows.append([lab,slash([d.p50,d.p95]),slash([d.lu_mean,d.backsolves_mean]) if strict else 'Not solved',
                     f'{100*d.fallback_mean:.1f}' if strict else 'N/A',
                     f'{max(d.res_f_max,d.res_a_max):.2e}' if strict else 'Not enforced'])
    out['b2_linear']=(['Single-request method','P50 / P95 (ms)','Mean LU / solves','Fallback (%)','Max. F or A residual'],rows)
    rows=[]
    for init,method in [('B1','JFNK'),('B2','JFNK')]+[(f'F3_{s}',m) for s in range(3) for m in ('JFNK','RebasedAdapt','AdaptNoRebase')]:
        d=thermal(init,method)
        rows.append([init,method,f'{int(d.success)}/{int(d.success+d.fail)}',slash([d.p50,d.p95],2),f'{d.total_s:.2f}',f'{d.outer_mean:.2f}'])
    out['b2_thermal']=(['Start','Method','Strict success','P50 / P95 (ms)','Panel (s)','Outer steps'],rows)
    return out

def values():
    r={}
    def p(k,v,file,rule):
        r['bst_'+k]=dict(value=str(v),source=B.name+'/'+file,rule=rule)
    d=js(B/'blind_manifest.json')
    for name,key in [('states','material_keys'),('mothers','center_keys')]:
        p(name,f'{len(d[key]):,}','blind_manifest.json',f'len({key})')
    for a,code in zip(ARMS[1:],('face','rms','loss','env')):
        d=one(csv('module_rank.csv'),arm=a)
        p(code,f'{pm(d.three_field_increment_pp)} [{pm(d.sim_lo)}, {pm(d.sim_hi)}]','module_rank.csv',a+' three-field increment and simultaneous interval')
    full,drop,env=(b1(ARMS[i]) for i in (0,3,4))
    for k,x in [('full',full),('drop',drop)]:
        p(k+'current',slash(x[['current_f_mean','current_a_mean']].mean()),'b1_ablation_summary.csv',k+' fresh macro physical face currents')
        p(k+'dual',f'{x.dual_worst.max():.3f}','b1_ablation_summary.csv',k+' fresh worst bilinear error')
    p('envtail',slash([full.power_worst.max(),env.power_worst.max()]),'b1_ablation_summary.csv','A0/A4 fresh worst power')
    d=csv('a0_drift.csv').query("role=='fresh'")
    for k,m,prec in [('driftp','power',3),('driftk','balance',2)]:
        p(k,f'{d[d.metric==m].max_abs_case_difference.max():.{prec}f}','a0_drift.csv',m+' max absolute case difference')
    r0,rc=lin('rqi_M5'),lin('rqi_cold')
    for k,a in [('m5','M5'),('ordered','ordered'),('splu','splu_arpack'),('rqi','rqi_M5'),('cold','rqi_cold')]:
        p(k,f'{lin(a).p50:.3f}','b2_linear_solvers.csv',a+' P50')
    p('rqiabs',f'{r0.p50:.2f}','b2_linear_solvers.csv','rqi_M5 P50, abstract rounding')
    for k,v in [('lurs',slash([r0.lu_mean,r0.backsolves_mean])),('casen',int(r0.n)),
                ('ordgain',f"{lin('ordered').p50/r0.p50:.2f}"),('coldgain',f'{rc.p50/r0.p50:.2f}'),
                ('fall',slash([100*r0.fallback_mean,100*rc.fallback_mean],1))]:
        p(k,v,'b2_linear_solvers.csv','paired strict aggregate: '+k)
    p('screen',f'{one(csv("linear_screening_accuracy.csv"),metric="power_pct")["mean"]:.3f}',
      'linear_screening_accuracy.csv','M5 timed singleton subset; mean power error')
    a,c=batch('M5'),batch('pool4_ordered')
    for k,v in [('batchm',slash(a.ms_per_case)),('batchcpu',slash(c.ms_per_case)),
                ('tput',rng(a.cases_per_second,0)),('tputratio',rng(a.cases_per_second.values/c.cases_per_second.values,1))]:
        p(k,v,'b2_linear_batch_throughput.csv','full V5 panel; M5 versus pool4 at batch 16 / 64: '+k)
    re=csv('rebase_paired.csv');w=warm('JFNK');reb=warm('RebasedAdapt');nr=warm('AdaptNoRebase')
    for k,y,rule in [('rebasems',re.paired_mean_ms,'rebased minus unrebased'),
                     ('rebaseci',re.hi,'upper limits of pointwise paired 95% intervals')]:
        p(k,f'−{abs(y.min()):.2f} and −{abs(y.max()):.2f}','rebase_paired.csv',rule)
    p('rebasegain',rng(re.query("start.str.startswith('F3_')",engine='python').total_ratio),'rebase_paired.csv','F3 total time ratio')
    p('rebasesteps',rng(-re.query("start.str.startswith('F3_')",engine='python').mean_outer_difference,2),'rebase_paired.csv','F3 mean outer steps saved')
    t1,t2=thermal('B1','JFNK'),thermal('B2','JFNK')
    for k,v in [('jsteps',rng(w.outer_mean,2)),('j50',rng(w.p50,2)),('j50abs',rng(w.p50,1)),('j95',rng(w.p95,2)),
                ('jpanel',rng(w.total_s,2)),('b150',f'{t1.p50:.2f}'),('b250',f'{t2.p50:.2f}'),
                ('b1outer',f'{t1.outer_mean:.2f}'),('b1panel',f'{t1.total_s:.2f}'),
                ('b2fail',f'{int(t2.fail)}/{int(t2.success+t2.fail)}'),('jpass',f'{int(w.success.min())}/{int((w.success+w.fail).max())}'),
                ('jfactor',rng(t1.p50/w.p50,2)),('jtotalfactor',rng(t1.total_s/w.total_s,2)),
                ('r50',rng(reb.p50,0)),('r95',rng(reb.p95,0)),('n95',rng(nr.p95,0))]:
        p(k,v,'thermal_solver_summary.csv','frozen thermal feedback panel, by initializer/algorithm: '+k)
    ob=csv('observer_comparison.csv')
    p('snap',f'{js(B/"cpu_audit.json")["bulk_snapshot_median_ms"]:.2f}','cpu_audit.json','observer bulk snapshot median')
    p('obzero',slash([ob.success_disagreements.sum(),ob.outer_disagreements.sum()],0),'observer_comparison.csv','success / outer step disagreements')
    d=nrow()
    for k,v in [('nfrom',d.balance_pcm),('nto',nrow(1).balance_pcm),('ndual',d.bilinear_pcm),('nr',d.radial_pcm),
                ('nnum',d.bili_numerator_pcm),('nden',d.bili_denominator_pcm)]:
        p(k,pm(v),'b2_nominal_decomposition.csv','F3 seed 2 manual hot/field swap: '+k)
    d=nom(csv('b2_nominal_assembly_terms.csv'))
    for k,fi in [('nnon',False),('nfuel',True)]:
        p(k,pm(d[d.fissile==fi].thermal_abs.sum(),2),'b2_nominal_assembly_terms.csv','signed thermal absorption, fissile='+str(fi))
    d=nom(csv('b2_nominal_shape_amplitude.csv')).query('group==2 and exact_hot==0')
    p('nshape',' / '.join(pm(one(d,swap=k).balance_pcm,2) for k in ('shape_only','inventory_only','whole_field')),
      'b2_nominal_shape_amplitude.csv','thermal shape-only / inventory-only / full group swap; fixed predicted hot coefficients')
    return r
