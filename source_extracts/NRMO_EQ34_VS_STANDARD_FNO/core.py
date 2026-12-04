# Verbatim implementation extracts. These blocks use project-specific imports.
# Dependencies and original full-file digests are documented in the package manifest.

# Original lines 39-48
def train_loss(i,m,t,y):
    if i>=2:return full_loss(m,t,y,0)
    g=m.geo;z=m(t);u,w,p=normalized(g,t.float(),z.float());v,q,p0=normalized(g,t.float(),y.float())
    ls=sum(((a-b).norm(dim=2)/b.norm(dim=2)).square().mean() for a,b in ((u,v),(w,q)))+rel(p,p0).square().mean()
    for a,b in ((u,v),(p,p0)):
        da,db=a[13::2]-a[12::2],b[13::2]-b[12::2]
        den=torch.maximum(db.flatten(1).norm(dim=1),.02*b[12::2].flatten(1).norm(dim=1))
        ls=ls+.006*((da-db).flatten(1).norm(dim=1)/den).square().mean()
    a=gross(g,t,z);b=gross(g,t,y);da=a[13::2]-a[12::2];db=b[13::2]-b[12::2]
    return 100*(ls+.0006*((da-db)/db.abs().clamp_min(.001)).square().mean())
