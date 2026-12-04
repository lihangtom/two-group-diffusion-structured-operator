# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 10-47
def strict(t,method,init=None):
    a,b,s,_,f=ph.matrices(t,2);n=len(f);cs=dict(lu=0,backsolves=0,steps=0,mv=0,fallback=0)
    def quality(u,w):
        au=np.stack([a@u[0],b@u[1]-s*u[0]]);q=f*u[1];k=(w[0]@q)/(w*au).sum()
        rf=np.linalg.norm(au-np.stack([q/k,0*q]))/np.linalg.norm(q/k)
        qa=f*w[0]/k;ra=np.linalg.norm(np.r_[a.T@w[0]-s*w[1],b.T@w[1]-qa])/np.linalg.norm(qa)
        return k,rf,ra,q.sum()/au.sum()
    def perron(fast):
        opts=dict(permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True}) if fast else {}
        A,B=splu(a,**opts),splu(b,**opts);cs['lu']+=2
        def one(adj):
            def op(x):
                cs['mv']+=1;cs['backsolves']+=2
                return A.solve((s if adj else f)*B.solve((f if adj else s)*x))
            h,v=eigs(LinearOperator((n,n),matvec=op,dtype='d'),k=1,which='LM',tol=2e-10,ncv=9 if fast else 16,v0=np.ones(n))
            x=v[:,0].real;x*=np.sign(x.sum());cs['backsolves']+=1
            return np.stack([x,B.solve(f*x)/h[0].real if adj else B.solve(s*x)])
        return one(False),one(True)
    if method=='rqi':
        if init is None:u=np.ones((2,n));w=u.copy()
        else:u,w=[z.copy() for z in init]
        A=sparse.bmat([[a,None],[-sparse.diags(s),b]],format='csc');F=sparse.csc_matrix((f,(np.arange(n),n+np.arange(n))),shape=A.shape)
        ok=False
        for it in range(8):
            k,rf,ra,kb=quality(u,w)
            if max(rf,ra)<1e-7 and min(u.min(),w.min())>0:ok=True;break
            if k<=0 or not np.isfinite(k):break
            try:fac=splu(A-F/k,permc_spec='MMD_AT_PLUS_A')
            except RuntimeError:break
            cs['lu']+=1;cs['steps']+=1;cs['backsolves']+=2
            u=fac.solve(F@u.ravel()).reshape(2,n);w=fac.solve(F.T@w.ravel(),trans='T').reshape(2,n)
            u*=np.sign(u.sum())/np.linalg.norm(u);w*=np.sign(w.sum())/np.linalg.norm(w)
            if it>1 and (u.min() < -1e-4 or w.min() < -1e-4):break
        if not ok:cs['fallback']=1;u,w=perron(True)
    else:u,w=perron(method=='ordered')
    k,rf,ra,kb=quality(u,w);assert max(rf,ra)<1e-7 and min(u.min(),w.min())>0,(method,k,rf,ra)
    q=f*u[1];P=np.bincount(ph.cell,weights=q,minlength=81)[ph.fuel]/(np.bincount(ph.cell,minlength=81)[ph.fuel]*q.sum())
    return np.r_[u.ravel()/q.sum(),w.ravel()/np.linalg.norm(w),P,k,kb],dict(**cs,res_f=rf,res_a=ra)
