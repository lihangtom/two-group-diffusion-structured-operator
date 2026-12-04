# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 7-9
class TiedConv(nn.Conv2d):
    def forward(self,x):
        return F.conv2d(x,even(self.weight),self.bias,padding=self.padding,groups=self.groups)

# Original lines 34-49
class Block(nn.Module):
    def __init__(self,w):
        super().__init__();self.spec=Spectral(w)
        self.depth=TiedConv(w,w,3,padding=1,groups=w);self.coarse=TiedConv(w,w,3,padding=1,groups=w)
        self.mix=nn.Conv2d(3*w,w,1);self.mlp=nn.Sequential(nn.Conv2d(w,w*2,1),nn.SiLU(),nn.Conv2d(w*2,w,1))
        self.norm=nn.GroupNorm(1,w);self.w=w
        v=torch.tensor([1.,2.,1.]);self.register_buffer('low',(v[:,None]*v[None,:]/16).expand(w,1,3,3).contiguous())

    def forward(self,h,faces,mask):
        def flow(d,g):return (d.reshape(len(h),2,-1,*d.shape[-2:])*g[:,:,None]).flatten(1,2)
        fx=flow(h[:,:,:,1:]-h[:,:,:,:-1],faces[0]);fy=flow(h[:,:,1:]-h[:,:,:-1],faces[1])
        div=F.pad(fx,(0,1))-F.pad(fx,(1,0))+F.pad(fy,(0,0,0,1))-F.pad(fy,(0,0,1,0))
        smooth=F.conv2d(h,self.low,padding=1,groups=self.w)
        coarse=F.interpolate(self.coarse(F.avg_pool2d(smooth,2)),size=(34,34),mode='bilinear',align_corners=False)
        z=F.silu(self.norm(self.mix(torch.cat([self.spec(h),self.depth(h)+coarse,h+.25*div],1))))
        return (z+self.mlp(z))*mask

# Original lines 68-71
def normalized(g,t,z):
    u,w=z[:,:2],z[:,2:];q=t[:,g.cell,6]*u[:,1];s=q.sum(-1)
    p=q.new_zeros(len(q),81).scatter_add_(1,g.cell.expand(len(q),-1),q)[:,g.fuel]
    return u/s[:,None,None],F.normalize(w.flatten(1)).reshape_as(w),p/(s[:,None]*g.area[g.fuel])

# Original lines 73-75
def conductance(g,t):
    d=t[:,g.cell,:2].transpose(1,2);a,b=d[:,:,g.i],d[:,:,g.j]
    return (2*a*b/((a+b)*g.h**2)).sqrt()
