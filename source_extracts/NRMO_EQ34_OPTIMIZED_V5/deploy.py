# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 15-27
class FrozenPhase(nn.Module):
    def __init__(self,m):
        super().__init__();self.down=m.down;self.up=m.up;self.n=m.n;self.q=m.q
        W=torch.complex(m.re[:,m.ri],m.im[:,m.ii]*m.sg[None,:,None,None])
        self.register_buffer('W',W.flatten(0,1).contiguous())
        self.register_buffer('e',torch.view_as_complex(m.e.float()).contiguous())
        self.register_buffer('d',torch.view_as_complex(m.d.float()).contiguous())
    def forward(self,h):
        l,r=self.down(h).chunk(2,1);x=torch.cat([even(l),odd(r)],1);b=len(h);n=self.n;q=self.q
        z=(self.e@x.to(self.e.dtype))@self.e.T
        v=z.reshape(b,2,q,n*n).permute(1,3,0,2).reshape(-1,b,q)
        v=torch.bmm(v,self.W).reshape(2,n*n,b,q).permute(2,0,3,1).reshape(b,2*q,n,n)
        return self.up(((self.d@v)@self.d.T).real.contiguous())

# Original lines 29-37
def prepare(m):
    m=copy.deepcopy(m)
    for mod in list(m.modules()):
        for name,v in list(mod.named_children()):
            if isinstance(v,PhaseKernel):setattr(mod,name,FrozenPhase(v))
            elif isinstance(v,TiedConv):
                c=nn.Conv2d(v.in_channels,v.out_channels,v.kernel_size,padding=v.padding,groups=v.groups,bias=v.bias is not None).to(v.weight)
                c.weight.data.copy_(even(v.weight));c.bias.data.copy_(v.bias);setattr(mod,name,c)
    return m.requires_grad_(False).eval()

# Original lines 39-42
def planned(m,arm):
    m=prepare(m);key=arm if arm in ('M0','M1','M4') else 'M5'
    if read(R/'layout.json')[key]=='channels_last':m.to(memory_format=torch.channels_last)
    return m

# Original lines 44-69
def algebra(g,t,raw,projected,risk=False):
    mat,rem,_,_=channels(g,t.double());d=mat[:,:2];s=mat[:,4];f=mat[:,6]
    u,w=raw.double().reshape(len(t),2,2,-1).unbind(1)
    if projected:
        c=(rem[:,1]*u[:,1]).sum(1)/(s*u[:,0]).sum(1)
        u=torch.stack([c[:,None]*u[:,0],u[:,1]],1)
    q=f*u[:,1];source=q.sum(1);r=rem*u+torch.stack([s*u[:,0],-s*u[:,0]],1)
    di,dj=d[:,:,g.i],d[:,:,g.j];h=2*di*dj/(di+dj)/g.h**2
    vu=u[:,:,g.i]-u[:,:,g.j];vw=w[:,:,g.i]-w[:,:,g.j]
    L=(h*vw*vu).sum((1,2));k=(w[:,0]*q).sum(1)/((w*r).sum((1,2))+L);kb=source/(rem*u).sum((1,2))
    p=q.new_zeros(len(t),81).scatter_add_(1,g.cell.expand(len(t),-1),q)
    out=(u/source[:,None,None],F.normalize(w.flatten(1)).reshape_as(w),p[:,g.fuel]/(source[:,None]*g.area[g.fuel]),k,kb)
    if not risk:return out
    def div(v):
        z=torch.zeros_like(u);ii=g.i.expand_as(v);jj=g.j.expand_as(v)
        return z.scatter_add_(2,ii,h*v).scatter_add_(2,jj,-h*v)
    f0=q/k[:,None];a0=f*w[:,0]/k[:,None];ze=torch.zeros_like(f0)
    rf=(r+div(vu)-torch.stack([f0,ze],1))/f0.norm(dim=1)[:,None,None]
    ra=(rem*w+torch.stack([s*(w[:,0]-w[:,1]),ze],1)+div(vw)-torch.stack([ze,a0],1))/a0.norm(dim=1)[:,None,None]
    xy=(g.cell//9-g.cell%9).double();shape=u[:,0]
    features=[rf.norm(dim=(1,2)),ra.norm(dim=(1,2)),1e5*(k-kb).abs()]
    for v in (rf,ra):
        assembly=v.new_zeros(len(v),2,81).scatter_add_(2,g.cell.expand_as(v),v)
        features += [assembly.norm(dim=(1,2)),(v*xy).sum(2).norm(dim=1),v.abs().amax((1,2))]
    features += [(q*xy).sum(1).abs()/source,shape.amax(1)/shape.mean(1)]
    return (*out,torch.stack(features,1))

# Original lines 71-73
def forward(m,t,risk=False):
    project=hasattr(m,'raw')
    return algebra(m.geo,t,m.raw(t) if project else m(t),project,risk)

# Original lines 75-95
class Graph:
    def __init__(self,m,t,cal=None,raw_features=False):
        # CUDA graphs replay addresses, so external parameters and calibration tensors must outlive capture.
        self.net=m;self.cal=cal
        self.inp=torch.empty_like(t);self.inp.copy_(t);self.host=torch.empty(t.shape,dtype=torch.float64,pin_memory=True)
        def work():
            out=forward(m,self.inp,cal is not None or raw_features)
            if cal is not None:
                x=(torch.log(out[-1].clamp_min(1e-14))-cal[0])/cal[1]
                out=(*out[:-1],(x@cal[2]+cal[3]).exp())
            return torch.cat([x.flatten() for x in out])
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):work()
        torch.cuda.current_stream().wait_stream(stream);self.cg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cg):self.out=work()
        self.dest=torch.empty(self.out.shape,dtype=self.out.dtype,pin_memory=True)
    def call(self,cpu):
        self.host.copy_(torch.from_numpy(cpu));self.inp.copy_(self.host,non_blocking=True)
        self.cg.replay();self.dest.copy_(self.out,non_blocking=True);torch.cuda.synchronize()
        return self.dest.numpy()
