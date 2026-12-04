# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 14-54
class Domain(nn.Module):
    def __init__(self):
        super().__init__();g=geometry(2);m=g['active'];self.h=g['h']
        def buf(k,x):self.register_buffer(k,torch.as_tensor(x))
        buf('tile',base_tiles().astype('f'));buf('ids',np.flatnonzero(m));buf('asm',g['assembly'].clip(0))
        buf('mask',m.astype('f'));cell=g['assembly'][m];buf('cell',cell)
        buf('area',np.bincount(cell,minlength=81).clip(1));buf('fuel',np.flatnonzero(base_tiles()[:,6]>0))
        yy,xx=np.where(m);idx=np.full(m.shape,-1);idx[m]=np.arange(len(xx))
        buf('mi',idx[xx,yy]);edges=[];ext=np.zeros(len(xx))
        for dy,dx in ((1,0),(0,1),(-1,0),(0,-1)):
            y,x=yy+dy,xx+dx;ok=(y>=0)&(x>=0)&(y<34)&(x<34)
            q=np.full(len(x),-1);q[ok]=idx[y[ok],x[ok]]
            ext+=(q<0)&(y>=0)&(x>=0)
            if dx+dy==1:edges.append(np.stack((np.where(q>=0)[0],q[q>=0])))
        ab=np.concatenate(edges,1);buf('i',ab[0]);buf('j',ab[1]);buf('ext',ext)
        arr=np.indices(m.shape).astype('f')/33
        buf('pos',np.stack((arr.sum(0)/2,(arr[0]-arr[1])**2,m.astype('f'))))

    def inputs(self,t):
        m=t.float()[:,self.asm].permute(0,3,1,2)*self.mask
        d=m[:,:2];f=m[:,6:7];s=m[:,4:5]
        r1=(m[:,2:3]+s+BUCKLING*d[:,:1]).clamp_min(.001)
        r2=(m[:,3:4]+BUCKLING*d[:,1:2]).clamp_min(.001)
        kin=f*s/(r1*r2)
        inv=torch.cat([kin,d[:,:1]/r1/170**2*1000,d[:,1:2]/r2/170**2*1000,s/r1],1)
        v=torch.where(self.tile>0,(t.float()/self.tile.clamp_min(1e-8)-1)*10,0.)[:,self.asm].permute(0,3,1,2)*self.mask
        feats=torch.cat([v,inv, self.pos.expand(len(t),-1,-1,-1),odd(v)*2,odd(kin)*2],1).contiguous()
        def face(a,b):return 2*a*b/(a+b).clamp_min(1e-8)
        return feats,(face(d[:,:,:,1:],d[:,:,:,:-1]),face(d[:,:,1:],d[:,:,:-1])),f

    def readout(self,t,fields):
        u,w=fields.double().reshape(len(t),2,2,-1).unbind(1);m=t.double()[:,self.cell].transpose(1,2)
        d=m[:,:2];s=m[:,4];q=m[:,6]*u[:,1];source=q.sum(1)
        removal=m[:,2:4]+BUCKLING*d+self.ext/(self.h*(self.h/(2*d)+1/ROBIN))
        r=removal*u+torch.stack([s*u[:,0],-s*u[:,0]],1)
        di,dj=d[:,:,self.i],d[:,:,self.j];g=2*di*dj/(di+dj)/self.h**2
        leak=(g*(w[:,:,self.i]-w[:,:,self.j])*(u[:,:,self.i]-u[:,:,self.j])).sum((1,2))
        k=(w[:,0]*q).sum(1)/((w*r).sum((1,2))+leak)
        kb=source/(removal*u).sum((1,2))
        pw=q.new_zeros(len(q),81).scatter_add_(1,self.cell.expand(len(q),-1),q)/source[:,None]
        return u/source[:,None,None],F.normalize(w.flatten(1)).reshape_as(w),pw[:,self.fuel]/self.area[self.fuel],k,kb

# Original lines 10-10
def even(x):return .5*(x+M(x))

# Original lines 11-11
def odd(x):return .5*(x-M(x))
