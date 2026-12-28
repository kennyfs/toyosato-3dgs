"""how much the viewer's opacity-compensated blur (blurAmount .3) dims a model that was trained with an uncompensated .3 px2 blur. No rendering: per splat factor sqrt(det/det_blur), averaged with the splat's own optical depth (opacity x blurred area)"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,json,numpy as np,multiprocessing as mp
X=D3+"/xfer/toyosato/"
def load(p):
    f=open(p,"rb"); h=b""
    while not h.endswith(b"end_header\n"): h+=f.readline()
    d=h.decode(); n=int(d.split("element vertex ")[1].split()[0]); N=[l.split()[-1] for l in d.splitlines() if l.startswith("property")]; A=np.memmap(p,np.float32,"r",offset=len(h),shape=(n,len(N))); c={k:i for i,k in enumerate(N)}; g=lambda *k:np.array(A[:,[c[x] for x in k]])
    q=g("rot_0","rot_1","rot_2","rot_3"); q/=np.linalg.norm(q,axis=1,keepdims=True); return g("x","y","z"),q,np.exp(g("scale_0","scale_1","scale_2")),1/(1+np.exp(-g("opacity")[:,0]))
def rot(q): w,x,y,z=q.T; return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(-1,3,3)
def cam(a):
    M,f=a; Rt=M[:3,:3].T; c=(P-M[:3,3])@Rt.T; z=c[:,2]; k=(z>.2)&(np.abs(c[:,0])<z)&(np.abs(c[:,1])<z); c=c[k]; z=z[k]; R=Rt@rot(Q[k]); S=(R*(Sc[k]**2)[:,None,:])@R.transpose(0,2,1); J=np.zeros((len(z),2,3)); J[:,0,0]=f/z; J[:,1,1]=f/z; J[:,0,2]=-f*c[:,0]/z**2; J[:,1,2]=-f*c[:,1]/z**2; C=J@S @ J.transpose(0,2,1); a_,b,d=C[:,0,0],C[:,0,1],C[:,1,1]; e=.3; det=np.maximum(a_*d-b*b,0); db=(a_+e)*(d+e)-b*b; comp=np.sqrt(det/db); w=O[k]*np.sqrt(db); smin=np.sqrt(np.maximum((a_+d)/2-np.sqrt(((a_-d)/2)**2+b*b),0)); i=np.argsort(smin); cw=np.cumsum(w[i])/w.sum(); return (w*comp).sum()/w.sum(),smin[i][np.searchsorted(cw,.5)],(w*(comp<.5)).sum()/w.sum(),np.average(z,weights=w)
for name,ply,tr in (("T","inT_out/T/run.ply","inT/holdout_T.json"),("Eb","inEb_out/Eb/run.ply","inEb/holdout_Eb.json"),("Lb","inLb_out/Lb/LbV.ply","inLb/holdout_Lb.json")):
    P,Q,Sc,O=load(X+ply); F=json.load(open(X+tr))["frames"]; F=[F[i] for i in np.linspace(0,len(F)-1,32).astype(int)]; M=[np.array(x["transform_matrix"])@np.diag([1,-1,-1,1.]) for x in F]
    for f in (720,1100,1600):
        with mp.get_context("fork").Pool(8) as p: r=np.array(p.map(cam,[(m,f) for m in M],chunksize=2))
        print(f"{name} ({len(P)/1e6:.2f} M) focal {f}px: optical depth in the viewer / as trained: mean {r[:,0].mean():.2f}, worst view {r[:,0].min():.2f}; median thin side of the splats {np.median(r[:,1]):.2f} px; share of depth in splats dimmed to less than half {r[:,2].mean():.2f}",flush=True)
