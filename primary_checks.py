from collections import Counter, defaultdict
from evidence import *
CHECKS=Counter()

def close(a,b,key,tol=2e-9):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol,err_msg=key)
    CHECKS[key]+=np.asarray(a).size

def linear():
    rng=np.random.default_rng(772813);Ts=[];intervals=[]
    with np.load(L/'blind_test_scores.npz') as q:
        fam,st,ids=q['group'],q['state'],q['center'];cols=list(q['keys'])
        for g in G:
            ix=np.flatnonzero((fam==g)&((st==0) if g=='ordinary' else True));mothers=np.unique(ids[ix]);n=len(mothers)
            batches=np.stack([ix[ids[ix]==m] for m in mothers])
            boot=rng.multinomial(n,np.full(n,1/n),size=10000)/n
            byarm={}
            for arm in df(L,'blind_summary').arm.unique():
                byarm[arm]=[]
                for s in range(3):
                    r=select(L,'blind_summary',arm=arm,family=g,seed=s).iloc[0];a=q[f'{arm}_{s}']
                    for metric in ('flux','adjoint','power','dual','balance','current_f','current_a','face_f','face_a','component','eq','closure'):
                        x=a[ix,cols.index(metric)]; close([x.mean(),np.quantile(x,.95),x.max()],[r[metric+j] for j in ('_mean','_p95','_worst')],'linear raw metrics')
                    stateix={v:dict(zip(ids[(fam==g)&(st==v)],np.flatnonzero((fam==g)&(st==v)))) for v in (-1,1)}
                    da=a[[stateix[1][m] for m in mothers]]-a[[stateix[-1][m] for m in mothers]]
                    e=da[:,cols.index('opp')];t=da[:,cols.index('opp_true')];defined=np.abs(t)>1e-9
                    numeric=max(r.flux_mean,r.adjoint_mean,r.power_mean,r.flux_worst/5,r.adjoint_worst/5,r.power_worst/5,r.dual_mean/25,r.balance_mean/25,r.dual_worst/100,r.balance_worst/100)<1
                    assert bool(r.strict)==bool(numeric and defined.any() and np.all((e*t)[defined]>0))
                    CHECKS['linear gates']+=1
                    byarm[arm].append(a[batches][:,:,:3].mean(1))
            for a in ARMS[:4]:
                delta=np.mean(byarm[ARMS[4]],0)-np.mean(byarm[a],0);theta=delta.mean(0);bs=boot@delta;sig=bs.std(0,ddof=1)
                Ts.append(abs(bs-theta)/sig);intervals.append((g,a,theta,sig))
        crit=np.quantile(np.concatenate(Ts,axis=1).max(1),.95);close(crit,js(L/'bootstrap_audit.json')['max_t_critical'],'linear max-t')
        for g,a,th,sd in intervals:
            for j,k in enumerate(('flux','adjoint','power')):
                z=forest().query('family==@g and control==@a and metric==@k').iloc[0]
                close([th[j],th[j]-crit*sd[j],th[j]+crit*sd[j]],[z.delta,z.simul_lo,z.simul_hi],'linear simultaneous limits')
    lat=df(L,'timing_samples')
    for r in df(L,'latency').itertuples():
        a=lat[(lat.arm==r.arm)&(lat.family==r.family)&(lat.seed==r.seed)]
        close(np.quantile(a.ms,[.5,.95]),[r.p50,r.p95],'linear elapsed samples')
    for seed in range(3):
        a=select(L,'training_audit',seed=seed);assert len(a)==5 and a.schedule.nunique()==1 and (a.updates==24000).all()
        assert js(L/'protocol.json')['idx'][str(seed)]==a.schedule.iloc[0]
    assert int(select(S,'blind_gate_summary',arm='S1_OrdPairUniform').passed.sum())==6

def hotcheck():
    for split in ('blind','cross_v3','canonical'):
        z=defaultdict(list)
        with (H/(split+'_rows.jsonl')).open() as f:
            for l in f:
                a=json.loads(l);z[a['tag']].append(a)
        for k in z:z[k].sort(key=lambda r:(r['j'],r['order']))
        for key in ('m1_head2head_gates','m2_picard_rebased_speedup','canonical_iaea_hfp'):
            if key=='canonical_iaea_hfp' and split!='canonical':continue
            src=select(H,key,split=split)
            for r in src.itertuples():
                cases=[x for x in z[r.tag] if r.group=='overall' or x['group']==r.group];c=[x for x in cases if 'err' in x]
                assert len(c)==r.success and len(cases)==r.n
                times=np.array([x['ms'] for x in cases])
                close([times.sum(),np.median(times),np.quantile(times,.95)],[r.ms_total,r.ms_p50,r.ms_p95],'thermal timings')
                for j in ('power','u','w','kbili','kbal','worst_cell_power'):
                    v=np.asarray([x['err'][j] for x in c])
                    close([v.mean(),v.max()],[getattr(r,j+'_mean'),getattr(r,j+'_worst')],'thermal fields and k')
                close(max(x['pde'] for x in c),r.fine_residual_max,'PDE residual',1e-14)
                if ':' in r.tag or r.tag.startswith('R'):
                    good=[x for x in c if x['res'] and max(*x['res'][:3],x['res'][-1])<1e-7 and x['res'][3]<.05]
                    assert len(good)==r.strict
                    close(np.mean([x['work']['outer'] for x in c]),r.outer_mean,'solver work')
                    if split=='blind' and r.group=='overall' and ':' in r.tag:
                        b1=[x['ms'] for x in z['B1:'+r.tag.split(':')[1]]]
                        close([sum(b1)/times.sum(),np.median(b1)/np.median(times),np.quantile(b1,.95)/np.quantile(times,.95)],[r.B1_over_method_ms_total,r.B1_over_method_ms_p50,r.B1_over_method_ms_p95],'speed ratios')
                else:
                    basic=all(getattr(r,j+'_mean')<=1 and getattr(r,j+'_worst')<=5 for j in ('power','u')) and max(r.kbili_worst,r.kbal_worst)<100 and len(c)==r.n
                    assert basic==r.basic and (basic and r.kbili_worst<30)==r.stretch
                    CHECKS['thermal gates']+=1
                if key=='canonical_iaea_hfp':
                    close([c[0]['ref_k'],*c[0]['ks']],[r.k_reference,r.k_bilinear,r.k_balance],'nominal k')
        if split!='blind':continue
        rows=z['F3_0'];rng=np.random.default_rng(945117);parts=[]
        for g in sorted({r['group'] for r in rows}):
            d=defaultdict(list)
            for i,r in enumerate(rows):
                if r['group']==g:d[r['fam']].append(i)
            mat=np.array(list(d.values()));parts.append(mat[rng.integers(len(mat),size=(2000,len(mat)))].reshape(2000,-1))
        idx=np.concatenate(parts,axis=1)
        for a in F[3:]:
            for b in F[:3]:
                for r in ci(a,b).itertuples():
                    vals=lambda k:np.array([v['err']['power'] for v in z[k]])
                    x,y=vals(r.reference),vals(r.candidate);u,v=x[idx].mean(1),y[idx].mean(1)
                    close([100*(1-y.mean()/x.mean()),*np.quantile(u-v,[.025,.975]),*np.quantile(100*(1-v/u),[.025,.975])],
                        [r.reduction_pct,r.ci025,r.ci975,r.reduction_lo,r.reduction_hi],'thermal paired bootstrap')
        for a,suf in [('F0','_PostProj'),('F1','_PostProj'),('F3','_RawNoProj')]:
            for s in range(3):
                k=f'{a}_{s}';v=z[k];u=z[k+suf]
                x=np.array([r['err']['power'] for r in v]);y=np.array([r['err']['power'] for r in u]);close(x,y,'unchanged power')
                assert max(abs(r['ks'][1]-t['ks'][1]) for r,t in zip(v,u))>1e-8
    for r in select(H,'posthoc_projection_ablation',split='blind').itertuples():
        for prefix,tag in [('primary',r.raw_tag),('switch',r.diagnostic)]:
            b=select(H,'m1_head2head_gates',tag=tag,split='blind',group=r.group).iloc[0]
            for k in ('power_worst','kbili_worst','kbal_worst','ms_p50','ms_p95'):
                close(getattr(r,prefix+'_'+k),b[k],'posthoc CSV concordance')
    for r in select(L,'posthoc_projection_ablation',role='blind_test').itertuples():
        b=select(L,'blind_summary',arm=r.arm,seed=r.seed,family=r.family).iloc[0]
        close([r.power_worst,r.dual_worst,r.balance_worst],[b.power_worst,b.dual_worst,b.balance_worst],'posthoc CSV concordance')
    for s in range(3):
        a=js(H/f'indices_{s}.json');assert not a['24000']['tensors_equal'] and js(H/'release.json')[f'indices_{s}.npy']==a['indices_sha256']
    with np.load(V/'train_in_index.npz') as a,np.load(H/'blind_in_index.npz') as b:
        assert not set(a['parents']) & set(b['parents']);assert set(b['p'][b['group']=='power'])=={.5,1.,1.5}
        assert a['p'].min()==.5 and a['p'].max()==1.5 and (a['p']==.5).any() and (a['p']==1.5).any()
