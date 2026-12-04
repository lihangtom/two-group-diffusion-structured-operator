# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 3-7
def err(a,b,order=2):
    if order==4:
        scale=b.flatten(1).abs().amax(1).clamp_min(1e-12).reshape([-1]+[1]*(a.ndim-1))
        a,b=a/scale,b/scale
    return (a-b).flatten(1).norm(p=order,dim=1)/b.flatten(1).norm(p=order,dim=1).clamp_min(1e-12)

# Original lines 8-8
def l24(a,b):return (err(a,b)+.35*err(a,b,4)).mean()

# Original lines 9-9
def tail(x):return x.square().mean().clamp_min(1e-20).sqrt()+.35*x.pow(4).mean().clamp_min(1e-30).pow(.25)

# Original lines 10-23
def objective(net,data,idx):
    a,b,c,z,k=[v[idx] for v in data]
    out,aux=outputs(net,a,b,c);u,w,tf,tm,pw,ks,q,_=out
    with torch.no_grad():ref,ar=hot(net,a,b,c,z)
    er=err(u,z[:,0])+err(pw,ref[4])+.32*err(w,z[:,1]);off=T0+c[:,None]
    curve=((ks[-1]-ks[-2])-(k[-1]-k[-2])).abs().mean()
    loss=er.mean()+.15*er.max()+.12*err(tf-off,ref[2]-off).mean()+1.5*(ks-k[:,None]).abs().mean()+.9*curve
    loss+=.23*(l24(u,ref[0])+l24(w,ref[1])+l24(pw,ref[4])+l24(q,ref[6]))+.1*(l24(tf-off,ref[2]-off)+l24(tm-off,ref[3]-off))
    peaks=torch.stack((q.amax(1)/b,(tf-off).amax(1)),1);target=torch.stack((ref[6].amax(1)/b,(ref[2]-off).amax(1)),1)
    loss+=.09*tail(peaks/target-1)+.25*l24(aux[0],ar[0])+.12*l24(aux[1],ar[1])
    loss+=sum(.11*l24(aux[2][:,j],ar[2][:,j]) for j in range(4))
    bal=aux[3]*k-1;loss+=7*tail(bal)+3*(ks[:,0]-k).abs().mean()
    priority=er.detach()+2*bal.detach().abs()
    return loss,priority
