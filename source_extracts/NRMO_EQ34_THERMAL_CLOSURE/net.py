# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 19-49
class PhaseKernel(nn.Module):
    # Partial DFT of a 96-cell zero embedding. Even ghost values fill [-14,-1];
    # 96 >= 2*(34+14)-1, so no two supported signed displacements alias.
    def __init__(self,w,q=22):
        super().__init__();self.q=q
        modes=[-20,-12,-7,-4,-2,-1,0,1,2,4,7,12,20];self.n=len(modes)
        reps={};ims={};rr=[];ii=[];ss=[]
        for y in modes:
            for x in modes:
                a=tuple(sorted((y,x)));b=tuple(sorted((-y,-x)));r=min(a,b)
                rr.append(reps.setdefault(r,len(reps)));ss.append(0 if a==b else 1 if a==r else -1)
                ii.append(0 if a==b else ims.setdefault(r,len(ims)))
        self.re=nn.Parameter(torch.randn(2,len(reps),q,q)*(.35/math.sqrt(q)))
        self.im=nn.Parameter(torch.randn(2,len(ims),q,q)*(.35/math.sqrt(q)))
        for k,v in [('ri',rr),('ii',ii),('sg',ss)]:self.register_buffer(k,torch.tensor(v))
        k=torch.tensor(modes,dtype=torch.float64)[:,None];j=torch.arange(34)
        phase=-2j*math.pi*k/96
        e=(phase*(14+j)).exp()+(j<14)*(phase*(13-j)).exp()
        d=(phase.conj()*(14+j)).exp().T.contiguous()/96
        for name,x in [('e',e),('d',d)]:self.register_buffer(name,torch.view_as_real(x).contiguous())
        self.down=nn.Conv2d(w,2*q,1);self.up=nn.Conv2d(2*q,w,1)

    def forward(self,h):
        l,r=self.down(h).chunk(2,1);x=torch.cat((even(l),odd(r)),1)
        e=torch.view_as_complex(self.e.to(h.dtype));d=torch.view_as_complex(self.d.to(h.dtype))
        z=(e@x.to(e.dtype))@e.T;b=len(h);n=self.n;q=self.q
        z=z.reshape(b,2,q,n*n).permute(1,3,0,2).reshape(2*n*n,b,q)
        W=torch.complex(self.re[:,self.ri],self.im[:,self.ii]*self.sg[None,:,None,None])
        v=torch.bmm(z,W.reshape(2*n*n,q,q)).reshape(2,n*n,b,q)
        v=v.permute(2,0,3,1).reshape(b,2*q,n,n)
        return self.up(((d@v)@d.T).real.contiguous())

# Original lines 8-12
def channels(g,t):
    m=t[:,g.cell].transpose(1,2);d=m[:,:2]
    outer=g.ext.to(t.dtype)/(g.h*(g.h/(2*d)+1/ROBIN))
    axial=BUCKLING*d
    return m,m[:,2:4]+axial+outer,axial,outer

# Original lines 14-17
def project(g,t,z):
    m,r,_,_=channels(g,t.double());z=z.double()
    c=(r[:,1]*z[:,1]).sum(1)/(m[:,4]*z[:,0]).sum(1)
    return torch.cat([c[:,None,None]*z[:,:1],z[:,1:]],1)

# Original lines 51-80
class Model(nn.Module):
    def __init__(self,mean,arm):
        super().__init__();self.arm=arm
        if arm!='D2_FullUpgrade':
            self.base=Wide(mean,'W6_Full');return
        w=72;self.geometry=Domain();self.register_buffer('mean',mean.clone())
        self.lift=nn.Conv2d(22,w,1)
        def block():
            b=Block(w);b.spec=PhaseKernel(w);return b
        self.enc=nn.ModuleList([block(),block()]);self.core=block()
        self.dec=nn.ModuleList([block(),block()])
        self.gate=nn.Parameter(torch.full((w,),.45))
        self.head=nn.Sequential(TiedConv(w,w,3,padding=1,groups=w),nn.Conv2d(w,w,1),nn.SiLU(),TiedConv(w,4,3,padding=1))
        assert 450000<=sum(p.numel() for p in self.parameters())<=700000
    @property
    def geo(self):return self.geometry if self.arm=='D2_FullUpgrade' else self.base.geo
    def raw(self,t):
        if self.arm!='D2_FullUpgrade':return self.base(t)
        x,face,f=self.geo.inputs(t);mask=self.geo.mask
        h=self.lift(x)*mask
        for b in self.enc:h=h+.65*b(h,face,mask)
        for _ in range(4):
            h=h+self.gate[None,:,None,None]*self.core(h,face,mask)
            h=h/((h.square()*f).sum((-2,-1),keepdim=True)/f.sum((-2,-1),keepdim=True)+1e-5).sqrt()
        for b in self.dec:h=h+.5*b(h,face,mask)
        v=self.head(h).flatten(2)[:,:,self.geo.ids];v=self.mean*(4*(v/4).tanh()).exp()
        return F.normalize(v.reshape(len(v),2,-1),dim=2).reshape_as(v)
    def forward(self,t):
        z=self.raw(t)
        return z if self.arm=='D0_BaseRepro' else project(self.geo,t,z)
