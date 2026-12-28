"""same instant, same direction, both lenses: brightness on the ring 87-93 deg off axis that both lenses see. Raw video frames, both streams. ring.py CLIP"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,os,json,numpy as np,cv2,av
cv2.setNumThreads(1); sys.path.insert(0,REPO); from toyo.lens import load_rig; import inspect
D=D3+"/toyosato/"; R=D+"s080/raw/insta360_videos/"; seg=sys.argv[1]; C=json.load(open(D+"hall/x2resp/curves.json")); LUT=np.stack([np.array(C["all_"+c],float) for c in "RGB"])/np.log(2)
F=sorted(f for f in os.listdir(R) if f.endswith(f"_{seg}.insv")); src=[(R+f,0) for f in F] if len(F)==2 else [(R+F[0],0),(R+F[0],1)]
from toyo.views import ViewRig; vr=ViewRig(); 
# directions in the rig frame -> fisheye pixel of each lens through the views' maps would lose the ring; use the lens objects themselves
import toyo.lens as TL; L=vr.lenses
az=np.radians(np.arange(0,360,5)); th=np.radians(np.array([87,88.5,90,91.5,93])); A,T_=np.meshgrid(az,th,indexing="ij"); d=np.stack([np.sin(T_)*np.cos(A),np.sin(T_)*np.sin(A),np.cos(T_)],-1)
uv=[l.project(d@l.R)[0] for l in L]
print(seg,"streams",[os.path.basename(p)[-14:]+":"+str(i) for p,i in src],"radius check",[np.hypot(*(u-1440).reshape(-1,2).T).round(0)[[0,2,4]].tolist() for u in uv])
cont=[]; 
for p,i in src: c=av.open(p); s=[x for x in c.streams.video if x.width>=2000][i]; s.codec_context.thread_count=2; cont.append((c,s))
dur=float(cont[0][1].duration*cont[0][1].time_base); ts=np.arange(1,dur-1,float(sys.argv[2]) if len(sys.argv)>2 else 3); out=[]
for t in ts:
    v=[]
    for (c,s),u in zip(cont,uv):
        c.seek(int(t/s.time_base),stream=s,backward=True); fr=next(c.decode(s)); im=cv2.blur(fr.to_ndarray(format="rgb24"),(15,15)); v.append((float(fr.pts*fr.time_base),im[u[...,1].round().astype(int).clip(0,2879),u[...,0].round().astype(int).clip(0,2879)]))
    if abs(v[0][0]-v[1][0])>1e-3: print("time mismatch",v[0][0],v[1][0]); continue
    a,b=v[0][1].astype(int),v[1][1].astype(int); ok=(a.min(-1)>18)&(b.min(-1)>18)&(a.max(-1)<230)&(b.max(-1)<230)
    if ok.sum()<60: continue
    q=np.stack([LUT[j][b[...,j]]-LUT[j][a[...,j]] for j in range(3)],-1); q=np.where(ok[...,None],q,np.nan); m=np.nanmedian(q.reshape(-1,3),0); cc=np.corrcoef(LUT[1][a[ok][:,1]],LUT[1][b[ok][:,1]])[0,1]; out.append((v[0][0],*m,np.nanstd(np.nanmedian(q[...,1],1)),cc))
o=np.array(out); np.save(os.path.dirname(os.path.abspath(__file__))+f"/ring_{seg}.npy",o)
g=o[:,2]; print(f"{seg}: {len(o)} instants | lens 1 minus lens 0, stop: G median {np.median(g):+.3f} sd {g.std():.3f} p5 {np.percentile(g,5):+.3f} p95 {np.percentile(g,95):+.3f} | R-G {np.median(o[:,1]-g):+.3f} B-G {np.median(o[:,3]-g):+.3f} | agreement of the two pictures along the ring r {np.median(o[:,5]):.3f}, scatter {np.median(o[:,4]):.3f}")
