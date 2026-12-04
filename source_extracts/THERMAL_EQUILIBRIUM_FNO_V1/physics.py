# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 41-44
def heat(q,offset):
    z=q
    for _ in range(4):z=H@z
    return T0+offset+GF*(.7*q+.3*z),T0+offset+GM*z

# Original lines 45-49
def xs(m,q,off):
    tf,tm=heat(q,off);delta=tm-T0
    return np.stack((m[0]*np.exp(.0010*delta),m[1]*np.exp(.0013*delta),
         m[2]*(1+DOP*(np.sqrt(tf)-np.sqrt(T0))),m[3]*np.exp(-.00035*delta),
         m[4]*np.exp(-.0016*delta),m[6]))

# Original lines 50-54
def blocks(xs):
    d=xs[:2];face=2*d[:,i]*d[:,j]/(d[:,i]+d[:,j])/h**2
    remove=xs[2:4]+BUCKLING*d+ex/(h*(h/(2*d)+1/ROBIN))
    remove=remove.copy();remove[0]+=xs[4]
    return face,remove

# Original lines 85-89
def actual(ss,u,k):
    f,r=blocks(ss);delta=f*(u[:,i]-u[:,j])
    av=r*u+np.stack([np.bincount(i,weights=e,minlength=n)-np.bincount(j,weights=e,minlength=n) for e in delta])
    av[1]-=ss[4]*u[0];ff=ss[5]*u[1]/k;av[0]-=ff
    return np.linalg.norm(av)/np.linalg.norm(ff)

# Original lines 90-107
class Mixer:
    def __init__(self,normalize=unit_source):self.normalize=normalize;self.R=[];self.G=[];self.best=np.inf;self.anchor=None;self.escape=0;self.beta=.55
    def step(self,q,qn,p,C):
        v=qn-q;rn=np.linalg.norm(v)
        if rn<self.best:
            self.best=rn;self.anchor=(q,v);self.escape=0
        else:self.escape+=1
        if self.escape>=9:
            x,r=self.anchor;self.R=[];self.G=[];self.escape=0;self.beta=max(.012,self.beta*.45);C['restarts']+=1
            return self.normalize(x+self.beta*r,p)
        self.R=(self.R+[v])[-8:];self.G=(self.G+[q+self.beta*v])[-8:]
        out=q+self.beta*v
        if len(self.R)>1:
            dr=np.diff(np.stack(self.R,1),axis=1);dg=np.diff(np.stack(self.G,1),axis=1)
            a=dr.T@dr;z=np.linalg.solve(a+np.eye(len(a))*max(1e-25,np.trace(a)*1e-10),dr.T@v)
            candidate=out-dg@z
            if np.linalg.norm(candidate-q)<=4*max(rn,1e-12):out=candidate
        return self.normalize(out,p)
