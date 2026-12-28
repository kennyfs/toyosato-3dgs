"""exact front-to-back compositing at random pixels, trained way (cov + .3, opacity as is) against the viewer's (blurAmount .3: cov + .3, opacity x sqrt(det/det')) and against a viewer that ignores resolution; base colour only. px.py NAME"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,json,numpy as np,multiprocessing as mp; 
X=D3+"/xfer/toyosato/"; NP=120
src=open(sys.path[0]+"/dim.py").read().split("def cam(a)")[0]; exec(src)
def dc(p):
    f=open(p,"rb"); h=b""
    while not h.endswith(b"end_header\n"): h+=f.readline()
    d=h.decode(); n=int(d.split("element vertex ")[1].split()[0]); N=[l.split()[-1] for l in d.splitlines() if l.startswith("property")]; A=np.memmap(p,np.float32,"r",offset=len(h),shape=(n,len(N))); return .5+.28209479*np.array(A[:,[N.index(f"f_dc_{i}") for i in range(3)]])
def view(a):
    M,f,seed=a; rng=np.random.default_rng(seed); Rt=M[:3,:3].T; c=(P-M[:3,3])@Rt.T; z=c[:,2]; k=np.flatnonzero((z>.05)&(np.abs(c[:,0])<1.6*z)&(np.abs(c[:,1])<1.6*z))
    if len(k)<100: return []
    k=k[np.argsort(z[k])]; c=c[k]; z=z[k]; R=Rt@rot(Q[k]); S=(R*(Sc[k]**2)[:,None,:])@R.transpose(0,2,1); J=np.zeros((len(z),2,3),np.float32); J[:,0,0]=f/z; J[:,1,1]=f/z; J[:,0,2]=-f*c[:,0]/z**2; J[:,1,2]=-f*c[:,1]/z**2; C=J@S @ J.transpose(0,2,1); A_,b,d=C[:,0,0],C[:,0,1],C[:,1,1]; det=np.maximum(A_*d-b*b,0); u=f*c[:,:2]/z[:,None]; o=[]; W=720*f/f0; e2=.3*(f/f0)**2
    V={}
    for n,e,co in (("train",.3 if f==f0 else e2,0),("viewer",.3,1),("plain .3",.3,0)): a1,d1=A_+e,d+e; D=a1*d1-b*b; V[n]=(d1/D,a1/D,-b/D,O[k]*(np.sqrt(det/D) if co else 1))
    rad=3.4*np.sqrt(np.maximum(A_,d)+e2+.3)
    for px in rng.uniform(-.95*W,.95*W,(NP,2)):
        q=np.flatnonzero((np.abs(u[:,0]-px[0])<rad)&(np.abs(u[:,1]-px[1])<rad)); r=[]
        for n,(i,j,l,op) in V.items(): dx,dy=(px-u[q]).T; al=op[q]*np.exp(-.5*(i[q]*dx*dx+j[q]*dy*dy+2*l[q]*dx*dy)); al=np.minimum(al,.9999); T=np.concatenate([[1],np.cumprod(1-al)]); w=al*T[:-1]; r+=[1-T[-1],*(w@DC[k[q]])]
        o.append(r)
    return o
name=sys.argv[1]; ply,tr={"T":("inT_out/T/run.ply","inT/holdout_T.json"),"Eb":("inEb_out/Eb/run.ply","inEb/holdout_Eb.json"),"Lb":("inLb_out/Lb/LbV.ply","inLb/holdout_Lb.json"),"dep":("m3_m3/none","")}[name]
P,Q,Sc,O=load(X+ply); DC=dc(X+ply).clip(0,1); F=json.load(open(X+tr))["frames"]; F=[F[i] for i in np.linspace(0,len(F)-1,16).astype(int)]; M=[np.array(x["transform_matrix"])@np.diag([1,-1,-1,1.]) for x in F]; f0=720
for f in (720,1400):
    with mp.get_context("fork").Pool(4) as p: r=np.array([y for x in p.map(view,[(m,f,i) for i,m in enumerate(M)],chunksize=1) for y in x])
    t=r[:,0]>.5; dv=np.abs(r[t,5:8]-r[t,1:4]).max(1)*255; dp=np.abs(r[t,9:12]-r[t,1:4]).max(1)*255; print(f"{name} focal {f}: {t.sum()} px | opacity trained {r[t,0].mean():.4f} viewer {r[t,4].mean():.4f} | colour difference viewer vs trained, levels of 255: median {np.median(dv):.1f} p90 {np.percentile(dv,90):.1f} max {dv.max():.0f} | with preBlur .3 instead: median {np.median(dp):.1f} p90 {np.percentile(dp,90):.1f}",flush=True)
