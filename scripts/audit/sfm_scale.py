import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,pycolmap,numpy as np,collections
M=pycolmap.Reconstruction(sys.argv[1]); fps=float(sys.argv[2]); im0=next(iter(M.images.values())); P=collections.defaultdict(dict)
for im in M.images.values():
    v,k=im.name.split("/")[-2:]
    if v in("L0C","L1C","L0L","L1L"): P[k[:10]][v]=im.projection_center()
g=[np.linalg.norm(d[a]-d[b]) for d in P.values() for a,b in (("L0L","L1L"),("L0C","L1C")) if a in d and b in d]
ks=sorted(P); C={k:next(iter(P[k].values())) for k in ks}; s=[np.linalg.norm(C[a]-C[b])/((int(b[4:])-int(a[4:]))/fps) for a,b in zip(ks[:-1],ks[1:]) if a[:3]==b[:3] and int(b[4:])>int(a[4:])]
print(sys.argv[3],"frames",len(ks),"gap %.4f"%np.median(g) if g else "gap ?","speed p50 %.2f p90 %.2f per s"%tuple(np.percentile(s,[50,90])))
