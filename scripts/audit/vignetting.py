"""vignetting, difference between the two lenses and white balance drift, from the SfM tracks of 080-083: the same 3D point in several photos, brightness against its distance from the lens centre.
log2 L(obs) = a(point) + g(frame, lens) + V(lens, radius bin); robust alternating fit per channel. Values are linearised with the measured camera curve (curves.json all_*), clipped / dark values dropped. vig.py [every n-th frame]"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,json,collections,numpy as np,cv2,pycolmap,multiprocessing as mp
cv2.setNumThreads(1); sys.path.insert(0,REPO); from toyo.views import ViewRig
D=D3+"/toyosato/"; M=pycolmap.Reconstruction(D+"s080/sfm2/sparse_global_nqdp/0"); vr=ViewRig(); C=json.load(open(D+"hall/x2resp/curves.json")); LUT=np.stack([np.array(C["all_"+c],float) for c in "BGR"]); assert LUT.shape[1]==256; ST=int(sys.argv[1]) if len(sys.argv)>1 else 1
L={i:p.track.length() for i,p in M.points3D.items()}; W=[]
fr=sorted({im.name.split("/")[1] for im in M.images.values()}); keep=set(fr[::ST])
for im in M.images.values():
    v,k=im.name.split("/")
    if k not in keep: continue
    P=[(p.xy[0],p.xy[1],p.point3D_id) for p in im.points2D if p.has_point3D() and L[p.point3D_id]>=5]
    if len(P)>10: W.append((v,k,np.array(P)))
def f(a):
    v,k,P=a; im=cv2.imread(D+f"s080/v1/images/{v}/{k}")
    if im is None: return None
    im=cv2.blur(im,(9,9)); x=P[:,0].astype(int).clip(0,1439); y=P[:,1].astype(int).clip(0,1439); c=im[y,x]; mx,my=vr.maps[v]; r=np.hypot(mx[y,x]-1440,my[y,x]-1440); ok=(c.min(1)>20)&(c.max(1)<225)
    return np.c_[P[ok,2],np.full(ok.sum(),fr.index(k)),np.full(ok.sum(),int(v[1])),r[ok],np.stack([LUT[j][c[ok,j]] for j in range(3)],1)]
with mp.get_context("fork").Pool(8) as p: A=np.concatenate([x for x in p.map(f,W,chunksize=16) if x is not None])
_,pt=np.unique(A[:,0],return_inverse=True); fi=A[:,1].astype(int); le=A[:,2].astype(int); g=fi*2+le; _,g2=np.unique(g,return_inverse=True); B=(A[:,3]//150).astype(int).clip(0,9); b=le*10+B; print(len(A),"observations,",pt.max()+1,"points,",len(set(fi)),"frames")
S=slice(1300,1500); print("curve slope check, log2 units per 8 bit step near 128:",(LUT[:,132]-LUT[:,124]).round(3))
def med(i,x,w,n): s=np.bincount(i,w*x,n); return s/np.maximum(np.bincount(i,w,n),1e-9)
R={}
for nm,Y in (("G brightness",A[:,5]),("R-G",A[:,6]-A[:,5]),("B-G",A[:,4]-A[:,5])):
    a=np.zeros(pt.max()+1); e=np.zeros(g2.max()+1); V=np.zeros(20); w=np.ones(len(Y))
    for it in range(60):
        a=med(pt,Y-e[g2]-V[b],w,len(a)); e=med(g2,Y-a[pt]-V[b],w,len(e)); V=med(b,Y-a[pt]-e[g2],w,20); V[:10]-=V[2]; V[10:]-=V[12]; r=Y-a[pt]-e[g2]-V[b]; s=1.48*np.median(np.abs(r)); w=1/(1+(r/(2*s))**2)
    n=np.bincount(b,minlength=20); print(nm,"| noise %.2f stop"%s); 
    for l in (0,1): print("  lens",l,"by radius px (0 at 300-450): "," ".join(f"{i*150+75}:{V[l*10+i]:+.2f}" for i in range(10) if n[l*10+i]>2000))
    E={}; 
    for q in np.unique(g): E[q]=e[g2[np.flatnonzero(g==q)[0]]] if False else None
    u,ix=np.unique(g2,return_index=True); G=dict(zip(g[ix],e[u])); d=np.array([(k//2,G[k]-G[k-1]) for k in G if k%2==1 and k-1 in G]); seg=np.array([fr[int(x)][:3] for x in d[:,0]]); print("  lens 1 minus lens 0: median %+.3f, p5 %+.3f, p95 %+.3f stop"%(np.median(d[:,1]),*np.percentile(d[:,1],[5,95])),{s:round(float(np.median(d[seg==s,1])),3) for s in sorted(set(seg))})
    if nm!="G brightness":
        l1=np.array(sorted((k//2,G[k]) for k in G if k%2==1)); sg=np.array([fr[int(x)][:3] for x in l1[:,0]]); print("  drift of lens 1 over the clips: p5..p95 %.2f stop; largest change between neighbouring key frames p99 %.3f"%(np.subtract(*np.percentile(l1[:,1],[95,5])),np.percentile(np.abs(np.diff(l1[:,1])),99)),{s:"%.2f..%.2f"%tuple(np.percentile(l1[sg==s,1],[5,95])) for s in sorted(set(sg))})
