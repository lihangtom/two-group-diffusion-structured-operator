# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 3-9
class Rebased(Mixer):
    def __init__(self):super().__init__();self.X=[]
    def step(self,q,qn,p,C):
        assert len(self.R)==len(self.X)
        self.G=[x+self.beta*r for x,r in zip(self.X,self.R)]
        out=super().step(q,qn,p,C);self.X=(self.X+[q])[-len(self.R):] if self.R else []
        return out

# Original lines 11-31
def picard(t,p,o,initial,schedule):
    assert schedule in ('Fixed','RebasedAdapt')
    adaptive=schedule=='RebasedAdapt';old,q,v0,w0,kp,C,res0=initial
    mix=Rebased() if adaptive else Mixer();m=t[cell].T;f=m[6];err=min(1.,res0) if adaptive else 1.;res=res0
    C['pde_checks']=0
    for it in range(160):
        ss=xs(m,q,o);ab=mats(ss);lu=factor(ab,C);C['outer']+=1
        etol=float(np.clip(.007*min(1.,res),2e-12,5e-6)) if adaptive else min(2e-6,max(2e-12,.008*err))
        k,u=eigpair(ab,ss,lu,C,v0,False,etol);u=norm(u,f,p);qn=f*u[1];sh=xs(m,qn,o)
        err=rel(qn,q);field=rel(u,old) if old is not None else 1.;dk=abs(k-kp)*1e5
        cr=max(rel(a,b) for a,b in zip(sh,ss));conv=max(err,field,cr)<1e-7 and dk<.05
        if adaptive or conv:prev,res=res,actual(sh,u,k);C['pde_checks']+=1
        if conv and res<1e-7:
            ka,w=eigpair(ab,ss,lu,C,w0,True,1e-11);assert abs(ka-k)*1e5<.05
            return u,w/np.linalg.norm(w),k,C,[err,field,cr,dk,res],res0
        if adaptive:
            beta=np.interp(np.log10(max(res,1e-15)),np.log10([.003,.01,.05,.10]),[.85,.84,.65,.55])
            cut=1. if C['restarts'] else float(np.clip(2*(res/max(prev,1e-30)-1.),0,1))
            mix.beta=float(beta*(1-cut)+.45*cut)
        q=mix.step(q,qn,p,C);v0=u[1];old=u;kp=k
    raise RuntimeError(f'Picard cap: {res=}; {C=}')
