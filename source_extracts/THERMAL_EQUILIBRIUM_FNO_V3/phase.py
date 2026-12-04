# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 5-56
class PhaseEquilibriumFNO(Equilibrium):
    def __init__(self,mean,exact=False):
        super().__init__(mean)
        for k in ('lift','stem','cellblock','gate','up','fine','boot'):delattr(self,k)
        self.exact=exact;w=64 if exact else 40
        def block():
            b=Block(w);b.spec=PhaseKernel(w,q=12 if exact else 10);return b
        self.pre=TiedConv(13 if exact else 11,8,3,padding=1);self.lift=nn.Conv2d(34,w,1)
        self.enc=nn.ModuleList([block(),block()]);self.core=block();self.dec=nn.ModuleList([block(),block()])
        self.gate=nn.Parameter(torch.full((w,),.45));self.up=nn.Conv2d(w,12,1)
        if not exact:self.temp=nn.Conv2d(20,1,1)
        self.fine=TiedConv(20,12,3,padding=1);self.out=TiedConv(12,4 if exact else 6,3,padding=1)
        if exact:
            yy,xx=np.indices(active.shape)/68
            self.register_buffer('template',torch.tensor(np.exp(-1.8*(xx**2+yy**2))*active,dtype=torch.float32))
            self.register_buffer('cover',F.avg_pool2d(self.maskfine[None,None],5,stride=1,padding=2).clamp_min(.04))
        nn.init.normal_(self.out.weight,std=.003);nn.init.zeros_(self.out.bias)
        self.register_buffer('mirror',torch.tensor(mir));self.register_buffer('mtile',torch.tensor(mt))
    def forward(self,t,p,dt):
        x,faces,f=self.geo.inputs(t);mask=self.geo.mask
        ctrl=torch.stack((p-1,dt/15,(p-1)*dt/15,p.square()-1),1).float()
        v=torch.where(self.geo.tile>0,(t.float()/self.geo.tile.clamp_min(1e-8)-1)*10,0)[:,self.pix].permute(0,3,1,2)
        a=torch.cat((v*self.maskfine,ctrl[:,:,None,None]*self.maskfine),1)
        if self.exact:
            cold=t.float()[:,self.pix,6][:,None]*self.template
            nominal=cold*(p.float()*n/cold.sum((1,2,3)))[:,None,None,None]
            sm=F.avg_pool2d(nominal,5,stride=1,padding=2)/self.cover
            dh=dt.float()[:,None,None,None]+GM*sm
            proxy=torch.cat(((dt.float()[:,None,None,None]+GF*(.7*nominal+.3*sm))/120,dh/30),1)
            a=torch.cat((a,proxy*self.maskfine),1)
        pre=F.silu(self.pre(a))*self.maskfine
        z=self.lift(torch.cat((x,ctrl[:,:,None,None]*mask,F.avg_pool2d(pre,2)),1))*mask
        for b in self.enc:z=z+.65*b(z,faces,mask)
        for _ in range(4):
            z=z+self.gate[None,:,None,None]*self.core(z,faces,mask)
            z=z/((z.square()*f).sum((-2,-1),keepdim=True)/f.sum((-2,-1),keepdim=True)+1e-5).sqrt()
        for b in self.dec:z=z+.5*b(z,faces,mask)
        a=torch.cat((F.interpolate(self.up(z),scale_factor=2,mode='bilinear',align_corners=False),pre),1)
        y=F.silu(self.fine(a))*self.maskfine
        if not self.exact:dh=dt.float()[:,None,None,None]+14*p.float()[:,None,None,None]*F.softplus(self.temp(a))
        d=t.float()[:,self.pix,:2].permute(0,3,1,2)*torch.cat(((.001*dh).exp(),(.0013*dh).exp()),1)*self.maskfine
        def flux(v,i,j):
            g=2*i*j/(i+j).clamp_min(1e-8)
            return (v.unflatten(1,(2,6))*g[:,:,None]).flatten(1,2)
        fx=flux(y[:,:,:,1:]-y[:,:,:,:-1],d[:,:,:,1:],d[:,:,:,:-1]);fy=flux(y[:,:,1:]-y[:,:,:-1],d[:,:,1:],d[:,:,:-1])
        div=F.pad(fx,(0,1))-F.pad(fx,(1,0))+F.pad(fy,(0,0,0,1))-F.pad(fy,(0,0,1,0))
        l=self.out(y+.25*div).flatten(2)[:,:,self.fid]
        sym=(t==t[:,self.mtile]).flatten(1).all(1)
        # Remove roundoff in the fixed-point space of the reflection, not for asymmetric inputs.
        l=torch.where(sym[:,None,None],(l+l[:,:,self.mirror])*.5,l)
        raw=(self.mean*(5*(l[:,:4]/5).tanh()).exp()).reshape(-1,2,2,n)
        return raw if self.exact else (raw,l[:,4:])

# Original lines 81-82
class ExactHeatPhaseEqFNO(PhaseEquilibriumFNO):
    def __init__(self,mean):super().__init__(mean,exact=True)

# Original lines 58-79
def hot(model,t,p,o,raw,head=None,auxiliary=True):
    m=t[:,model.fc].transpose(1,2);u,w=raw.unbind(1);q=m[:,6]*u[:,1]
    u=u*(p/q.mean(1))[:,None,None];q=m[:,6]*u[:,1];smooth=q
    for _ in range(4):smooth=.24*smooth+.19*smooth[:,model.nb].sum(1)
    rises=torch.stack((GF*(.7*q+.3*smooth),GM*smooth),1)
    inc=rises if head is None else rises*(.25*head.tanh()).exp()
    tf,tm=(inc+o[:,None,None]+T0).unbind(1);de=tm-T0
    d=m[:,:2]*torch.stack(((.001*de).exp(),(.0013*de).exp()),1)
    ab=m[:,2:4]*torch.stack((1+DOP*(tf.sqrt()-T0**.5),(-.00035*de).exp()),1);s=m[:,4]*(-.0016*de).exp()
    bound=model.exterior.to(d)/(h*(h/(2*d)+1/ROBIN));loss=ab+BUCKLING*d+bound
    beta=(loss[:,1]*u[:,1]).sum(1)/(s*u[:,0]).sum(1);u=torch.stack((u[:,0]*beta[:,None],u[:,1]),1)
    w=F.normalize(w.flatten(1)).reshape_as(w)
    di,dj=d[:,:,model.ii],d[:,:,model.jj];edge=2*di*dj/(di+dj)/h**2
    du=u[:,:,model.ii]-u[:,:,model.jj];dw=w[:,:,model.ii]-w[:,:,model.jj]
    au=loss*u+torch.stack((s*u[:,0],-s*u[:,0]),1);lb=(loss*u).sum((1,2))
    ks=torch.stack(((w[:,0]*q).sum(1)/((w*au).sum((1,2))+(edge*du*dw).sum((1,2))),q.sum(1)/lb),1)
    pw=q.new_zeros(len(t),81).scatter_add_(1,model.fc.expand(len(t),-1),q)[:,model.fuelid]/model.arFuel
    result=(u,w,tf,tm,pw,ks,q,beta)
    if not auxiliary:return result,None
    rates=torch.stack(((ab*u).sum(1),(BUCKLING*d*u).sum(1),(bound*u).sum(1),q),1)
    defect=((loss[:,1]*u[:,1]).sum(1)-(s*u[:,0]).sum(1)).abs()/(s*u[:,0]).sum(1)
    return result,(edge*du,edge*dw,rates,lb/q.sum(1),rises,inc,defect)

# Original lines 85-89
def outputs(model,t,p,o,fp64=False,auxiliary=True):
    raw=model(t,p,o);t,p,o=(v.double() for v in (t,p,o)) if fp64 else (t,p,o)
    if isinstance(raw,tuple):
        z,head=raw;return hot(model,t,p,o,z.to(t),head.to(t),auxiliary)
    return hot(model,t,p,o,raw.to(t),None,auxiliary)
