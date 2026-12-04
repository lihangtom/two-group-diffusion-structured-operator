# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 52-65
class Periodic(PhaseKernel):
    # Same two parity banks and all their parameters; only the transform/grid changes.
    def __init__(self,w):
        super().__init__(w);ky,kx=torch.meshgrid(torch.arange(-6,7),torch.arange(7),indexing='ij')
        self.register_buffer('take',(ky%34*18+kx).flatten())
        self.register_buffer('orbit',((ky+6)*13+kx+6).flatten())
    def forward(self,h):
        a,b=self.down(h).chunk(2,1);x=torch.cat([even(a),odd(b)],1);z=torch.fft.rfft2(x).flatten(2)
        q=self.q;n=len(self.take);B=len(h);idx=self.orbit
        W=torch.complex(self.re[:,self.ri[idx]],self.im[:,self.ii[idx]]*self.sg[idx][None,:,None,None])
        v=z[:,:,self.take].reshape(B,2,q,n).permute(1,3,0,2).reshape(2*n,B,q)
        v=torch.bmm(v,W.reshape(2*n,q,q)).reshape(2,n,B,q).permute(2,0,3,1).reshape(B,2*q,n)
        out=torch.zeros_like(z).index_copy(2,self.take,v)
        return self.up(torch.fft.irfft2(out.reshape(B,2*q,34,18),s=(34,34)))

# Original lines 100-113
def make(i,mean,mu,sd):
    if i<2:m=Vanilla(i==1,mu,sd)
    else:
        m=Model(mean,'D2_FullUpgrade');w=72
        if i==2:
            for b in [*m.enc,m.core,*m.dec]:
                old=b.spec;b.spec=Periodic(w)
                b.spec.load_state_dict(old.state_dict(),strict=False)
        if i==3:
            m.geometry=FreeDomain();m.lift=nn.Conv2d(14,w,1)
            m.enc=nn.ModuleList([FreeBlock(w),FreeBlock(w)]);m.core=FreeBlock(w);m.dec=nn.ModuleList([FreeBlock(w),FreeBlock(w)])
            m.head=nn.Sequential(nn.Conv2d(w,w,3,padding=1,groups=w),nn.Conv2d(w,w,1),nn.SiLU(),nn.Conv2d(w,4,3,padding=1))
    assert 653586<=count(m)<=694014,(i,count(m))
    return m
