# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 13-59
def jfnk(t,p,o,ini):
    old,q,v0,w0,k0,C,ri=ini;m=t[ws.cell].T;f=m[6];n=len(f)
    C.update(jv=0,gmres_iter=0,gmres_info_nonzero=0,line_backtrack=0,eval=0,pde_checks=0,coupled_lu=0)
    if old is None:
        u=ws.norm(np.stack([v0,v0]),f,p);ss=ws.xs(m,f*u[1],o);_,r=ws.blocks(ss);u[0]*=(r[1]@u[1])/(ss[4]@u[0]);k0=ws.readout(ss,u,np.ones_like(u))[1]
    else:u=old.copy()
    scale=np.sqrt((u*u).mean(1)).clip(1e-9)[:,None]
    x=np.r_[(u/scale).ravel(),k0];dk=np.inf;dc=np.inf
    def unpack(v):return v[:-1].reshape(2,n)*scale,v[-1]
    def residual(v):
        z,k=unpack(v);ss=ws.xs(m,f*z[1],o);face,r=ws.blocks(ss);du=face*(z[:,ws.i]-z[:,ws.j])
        az=r*z+np.stack([np.bincount(ws.i,weights=d,minlength=n)-np.bincount(ws.j,weights=d,minlength=n) for d in du])
        az[0]-=f*z[1]/k;az[1]-=ss[4]*z[0];C['eval']+=1
        return np.r_[az.ravel()/(p*np.sqrt(n)),(f*z[1]).mean()/p-1]
    for _ in range(36):
        u,k=unpack(x);ss=ws.xs(m,f*u[1],o);r=residual(x);rn=np.linalg.norm(r);pr=ws.actual(ss,u,k);C['pde_checks']+=1
        if max(pr,abs(r[-1]),dc)<1e-7 and dk<.05:
            if u.min()<=0:raise RuntimeError('nonprincipal forward branch')
            ab=ws.mats(ss);lu=ws.factor(ab,C);ka,w=ws.eigpair(ab,ss,lu,C,w0,True,1e-11)
            if abs(ka-k)*1e5>=.05 or w.min()<=0:raise RuntimeError('principal branch check')
            return u,w/np.linalg.norm(w),k,C,[dc,dc,dc,dk,pr],ri
        ab=ws.mats(ss);C['asm']+=1;C['outer']+=1
        # Bordered derivative of frozen-material diffusion plus source normalization.
        J=sparse.bmat([[ab[0],sparse.diags(-f/k)],[-sparse.diags(ss[4]),ab[1]]],format='csc')
        lu=splu(J+sparse.eye(2*n,format='csc')*2e-5,permc_spec='MMD_AT_PLUS_A')
        C['lu']+=1;C['coupled_lu']+=1
        col=lu.solve(np.r_[f*u[1]/k**2,np.zeros(n)]);C['solves']+=1;den=np.mean(f*col[n:])
        def pre(b):
            hh=lu.solve(b[:-1]*(p*np.sqrt(n)));C['solves']+=1
            dk0=((f*hh[n:]).mean()-b[-1]*p)/den
            return np.r_[((hh-dk0*col).reshape(2,n)/scale).ravel(),dk0]
        def mv(v):
            nv=np.linalg.norm(v)
            if not nv:return np.zeros_like(v)
            h=2e-7*(1+np.linalg.norm(x))/nv;C['jv']+=1
            return (residual(x+h*v)-r)/h
        def tick(_):C['gmres_iter']+=1
        shape=(len(x),)*2;dx,info=gmres(LinearOperator(shape,matvec=mv,dtype='d'),-r,M=LinearOperator(shape,matvec=pre,dtype='d'),
              rtol=np.clip(.2*np.sqrt(rn),.001,.15),atol=1e-13,restart=18,maxiter=3,callback=tick,callback_type='pr_norm')
        C['gmres_info_nonzero']+=int(info!=0)
        for j in range(18):
            a=.5**j;xn=x+a*dx;un,kn=unpack(xn)
            if kn>0 and (f*un[1]).min()>-.02*p and np.linalg.norm(residual(xn))<=(1-1e-4*a)*rn+1e-13:break
        else:raise RuntimeError('Newton line search exhausted')
        C['line_backtrack']+=j;dk=abs(kn-k)*1e5;dc=max(ws.rel(un,u),ws.rel(f*un[1],f*u[1]),
            max(ws.rel(i,j) for i,j in zip(ss,ws.xs(m,f*un[1],o))));x=xn
    raise RuntimeError('Newton outer cap')
