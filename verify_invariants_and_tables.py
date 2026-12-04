
"""Portable NumPy/SciPy verification. Never loads trained weights or calls a device."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import sys
sys.dont_write_bytecode=True
import json
import hashlib
from pathlib import Path
import re
import numpy as np

TOP=Path(__file__).resolve().parent

def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def manifest():
    d=json.loads((TOP/'package_manifest.json').read_bytes())
    actual={p.relative_to(TOP).as_posix() for p in TOP.rglob('*') if p.is_file()}
    assert actual==set(d['files'])|{'package_manifest.json'}
    for path,meta in d['files'].items():
        p=(TOP/path).resolve()
        assert p.is_relative_to(TOP) and checksum(p)==meta['sha256'],path
        if 'frozen_sha256' in meta and meta['kind']=='byte-identical':
            assert meta['frozen_sha256']==meta['sha256'],path
    return len(d['files'])

def invariants():
    rng=np.random.default_rng(14097)
    eps=np.finfo(float).eps
    d=np.arange(-47,48)
    assert len(np.unique(d%96))==len(d)
    assert len(set((i%96,j%96) for i in d for j in d))==len(d)**2

    modes=np.array([0,1,2,4,7,12,20,-20,-12,-7,-4,-2,-1])
    j=np.arange(34);omega=2*np.pi*modes[:,None]/96
    e=np.exp(-1j*omega*(14+j))+(j<14)*np.exp(-1j*omega*(13-j))
    b=np.exp(1j*omega*(14+j)).T/96
    x=rng.normal(size=(34,34))
    whole=np.zeros((96,96));ii=np.r_[np.arange(13,-1,-1),j]
    whole[:48,:48]=x[np.ix_(ii,ii)]
    spectrum=np.fft.fft2(whole)[np.ix_(modes%96,modes%96)]
    np.testing.assert_allclose(e@x@e.T,spectrum,atol=3000*eps,rtol=400*eps)
    k=rng.normal(size=(len(modes),len(modes)))+1j*rng.normal(size=(len(modes),len(modes)))
    perm=np.array([list(modes).index(-r) for r in modes])
    k=(k+k.T)/2
    k=(k+k[np.ix_(perm,perm)].conj())/2
    def transform(v):
        return b@((e@v@e.T)*k)@b.T
    for parity in (1,-1):
        v=(x+parity*x.T)/2;y=transform(v)
        np.testing.assert_allclose(transform(v.T),y.T,rtol=0,atol=16*eps)
        np.testing.assert_allclose(y.imag,0,rtol=0,atol=16*eps)

    # Synthetic positive two-group pencil on a fixed finite-volume graph.
    n=11;i=np.arange(n-1);j=i+1
    eface=np.eye(n)[i]-np.eye(n)[j]
    diffusion=rng.uniform(.6,1.4,size=(2,n));rem=rng.uniform(.2,.45,size=(2,n))
    blocks=[]
    for g in range(2):
        d0,d1=diffusion[g,i],diffusion[g,j]
        h=2*d0*d1/(d0+d1)
        ell=eface.T@(h[:,None]*eface)
        np.testing.assert_allclose(np.ones(n)@ell,0,rtol=0,atol=16*eps)
        u,w=rng.random((2,n))
        np.testing.assert_allclose(w@ell@u, (eface@w*h)@(eface@u),rtol=0,atol=16*eps)
        assert abs(w@ell@u)>100*eps
        blocks.append(ell+np.diag(rem[g]))
    s=rng.uniform(.16,.3,size=n);f=rng.uniform(.2,.6,size=n)
    fast,thermal=rng.uniform(.2,1,size=(2,n))
    beta=(rem[1]@thermal)/(s@fast)
    thermal_res=blocks[1]@thermal-s*(beta*fast)
    np.testing.assert_allclose(thermal_res.sum(),0,rtol=0,atol=16*eps)
    def shape(ug):
        src=f*ug[1]
        return np.bincount(np.arange(n)//3,weights=src)/src.sum()
    np.testing.assert_array_equal(shape((fast,thermal)),shape((beta*fast,thermal)))

    si=np.diag(s);z=np.zeros_like(si)
    A=np.block([[blocks[0]+si,z],[-si,blocks[1]]])
    F=np.block([[z,np.diag(f)],[z,z]])
    def principal(a,b):
        eigen,x=np.linalg.eig(np.linalg.solve(a,b))
        ix=eigen.real.argmax()
        y=x[:,ix].real
        return eigen[ix].real,y*np.sign(y.sum())
    k,u=principal(A,F);ka,w=principal(A.T,F.T)
    np.testing.assert_allclose(k,ka,atol=32*eps,rtol=0)
    du,dw=rng.uniform(-.1,.1,size=(2,2*n))
    def quotient(a,b):
        return b@F@a/(b@A@a)
    np.testing.assert_allclose([quotient(u+du,w),quotient(u,w+dw)],k,rtol=0,atol=32*eps)
    for factor in (1,.5,.25):
        a=u+factor*du;b=w+factor*dw
        defect=factor**2*(dw@(F-k*A)@du)
        np.testing.assert_allclose((quotient(a,b)-k)*(b@A@a),defect,rtol=0,atol=32*eps)
    return ['supported displacement injectivity and phase symmetry',
            'thermal closure, unchanged power, exact two-error remainder',
            'interior flux conservation and weighted left pairing']

def privacy_scan():
    # Check the actual payload, not references to omitted files in archival manifests.
    forbidden=re.compile(r'(?i)(?:\b[A-Z]:[\\/]|(?:^|[\s"=])/(?:home|Users|mnt|workspace)/|'
                         r'(?<![.\w\\])\\\\[a-z][\w.-]+\\\\|\\Us' r'ers\\|DESKTOP-[A-Z0-9-]+|LAPTOP-[A-Z0-9-]+)')
    credential=re.compile(
        r'(?i)(?:\b(?:gh[pousr]_[a-z0-9]{24,}|github_pat_[a-z0-9_]{30,}|'
        r'xox[baprs]-[a-z0-9-]{16,}|sk-(?:proj-)?[a-z0-9_-]{20,}|'
        r'AKIA[A-Z0-9]{16}|AIza[a-z0-9_-]{32,})\b|'
        r'-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|'
        r'\bBearer\s+[a-z0-9._~+/-]{20,}=*\b|'
        r'\b(?:access_token|api_key|client_secret|password|authorization)["\x27]?\s*[:=]\s*'
        r'["\x27][a-z0-9+._~/-]{12,}["\x27])'
    )
    private_file=re.compile(
        r'(?i)(?:^report\.md$|gap_analysis|zero_loophole|^proof_|^\.env(?:\.|$)|^\.git(?:$|/)|'
        r'^credentials?(?:\.|$)|(?:^|[/_])(?:monitor|watch|reservations|confirm_windows)\.jsonl$|'
        r'\.(?:log|pem|key|pfx|p12)$)'
    )
    types={'.txt','.md','.py','.json','.jsonl','.csv','.tex','.bib','.yaml','.yml'}

    def inspect(text,where):
        assert not forbidden.search(text),(where,'possible absolute path or hostname')
        assert not credential.search(text),(where,'possible credential')

    assert credential.search('gh'+'p_'+'a'*36)
    assert credential.search('-----BEGIN RSA '+'PRIVATE KEY-----')
    assert credential.search('api'+'_key="'+'a'*24+'"')
    count=0; arrays=0
    for p in TOP.rglob('*'):
        assert not p.is_symlink(),p.name
        if not p.is_file():continue
        rel=p.relative_to(TOP).as_posix()
        assert not private_file.search(p.name),(rel,'private or generated file')
        if p.suffix in types or p.name=='LICENSE':
            inspect(p.read_text(encoding='utf-8-sig'),rel)
            count+=1
        else:
            assert p.suffix=='.npz',(rel,'unrecognized binary')
            with np.load(p,allow_pickle=False) as z:
                for key in z.files:
                    inspect(key,rel)
                    a=z[key]
                    if a.dtype.kind in 'SU':
                        for value in np.unique(a):
                            inspect(value.decode('utf8') if isinstance(value,bytes) else str(value),rel)
                    else:assert a.dtype.kind in 'bifuc',(rel,key,'unexpected array type')
            arrays+=1
    return count,arrays

def main():
    files=manifest()
    sources,arrays=privacy_scan()
    props=invariants()
    from archived_score_checks import run
    results=run()
    print(json.dumps(dict(status='PASS',gpu_used=False,trained=False,benchmark_rerun=False,
                          hashed_payload_files=files,privacy_text_files=sources,privacy_npz_files=arrays,
                          absolute_paths_found=0,private_logs_found=0,credential_patterns_found=0,
                          propositions=props,computations=results),indent=2))

if __name__=='__main__':
    main()
