"""rolling shutter against the reprojection residuals, all in one (see rs.py): rolling_shutter.py MODEL READOUT_S FPS [nproc]"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,numpy as np,pycolmap,collections,multiprocessing as mp; from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,REPO); from toyo.views import ViewRig
M=pycolmap.Reconstruction(sys.argv[1]); RO=float(sys.argv[2]); FPS=float(sys.argv[3]); vr=ViewRig(); IM=collections.defaultdict(dict)
for i,im in M.images.items(): v,k=im.name.split("/"); IM[(k[:3],int(k[4:10]))][v]=i
P={}
for f,d in IM.items():
    v=next(iter(d)); T=M.images[d[v]].cam_from_world().matrix(); Rr=vr.R_rv[v]@T[:,:3]; C=-T[:,:3].T@T[:,3]; P[f]=(Rr,C-Rr.T@vr.C[v])
W={}
for s in {f[0] for f in P}:
    n=sorted(f[1] for f in P if f[0]==s)
    for i in range(1,len(n)-1):
        a,b=n[i-1],n[i+1]
        if b-a<=24: dt=(b-a)/FPS; A_,B_=P[(s,a)],P[(s,b)]; W[(s,n[i])]=(Ro.from_matrix(B_[0]@A_[0].T).as_rotvec()/dt,P[(s,n[i])][0]@(B_[1]-A_[1])/dt)
print({s:sum(f[0]==s for f in P) for s in {f[0] for f in P}},len(W),"frames with speeds; turning deg/s p50/p90 %.0f %.0f; walking m/s p50 %.2f"%(*np.degrees(np.percentile([np.linalg.norm(w) for w,_ in W.values()],[50,90])),np.median([np.linalg.norm(V) for _,V in W.values()])))
def one(f):
    w,V=W[f]; Js=[];rs=[];ts=[];ls=[]
    for v,i in IM[f].items():
        im=M.images[i]; o=[(p.xy,p.point3D_id) for p in im.points2D if p.has_point3D()]; o=[(x,M.points3D[q].xyz) for x,q in o if M.points3D[q].track.length()>=3]
        if len(o)<8: continue
        x=np.array([a for a,_ in o]); X=np.array([b for _,b in o]); T=im.cam_from_world().matrix(); c=X@T[:,:3].T+T[:,3]; ray=c/c[:,2:]; u=720*ray[:,:2]+720; r=x-u; k=np.hypot(*r.T)<20; x,c,ray,r=x[k],c[k],ray[k],r[k]; Rv=vr.R_rv[v]; J=np.zeros((len(x),2,6)); z=c[:,2]
        for j in range(3):
            er=Rv.T @ np.eye(3)[j]; dX=np.cross(er,c); J[:,0,j]=720*(dX[:,0]-ray[:,0]*dX[:,2])/z; J[:,1,j]=720*(dX[:,1]-ray[:,1]*dX[:,2])/z; J[:,0,3+j]=720*(er[0]-ray[:,0]*er[2])/z; J[:,1,3+j]=720*(er[1]-ray[:,1]*er[2])/z
        yi=np.clip(x[:,1].astype(int),0,1439); xi=np.clip(x[:,0].astype(int),0,1439); Js.append(J); rs.append(r); ts.append(np.c_[(vr.maps[v][1][yi,xi]/2880-.5)*RO,(vr.maps[v][0][yi,xi]/2880-.5)*RO]); ls.append(np.full(len(x),int(v[1])))
    if not rs: return None
    J=np.concatenate(Js); r=np.concatenate(rs); t=np.concatenate(ts); l=np.concatenate(ls)
    if len(r)<200: return None
    Q,_=np.linalg.qr(J.reshape(-1,6)); pr=lambda q:q-Q@(Q.T@q); r1=pr(r.ravel()); base=np.einsum("nij,j->ni",J,np.r_[w,-V]); Pm=np.stack([pr((base*(t[:,ax]*(l==le))[:,None]).ravel()) for le in (0,1) for ax in (0,1)],1); return np.degrees(np.linalg.norm(w)),r1@r1,len(r),Pm.T@Pm,Pm.T@r1
if __name__=="__main__":
    with mp.get_context("fork").Pool(8) as p: R=[x for x in p.map(one,list(W),chunksize=8) if x]
    for lo,hi in ((0,400),(25,400)):
        S=[x for x in R if lo<=x[0]<hi]; H=sum(x[3] for x in S); g=sum(x[4] for x in S); rr=sum(x[1] for x in S); k=np.linalg.solve(H,g); print(f"turning {lo}-{hi} deg/s, {len(S)} frames | slope lens0 rows {k[0]:+.2f} cols {k[1]:+.2f} | lens1 rows {k[2]:+.2f} cols {k[3]:+.2f} | explains {100*g@k/rr:.1f} % of the residual energy, rms {np.sqrt(rr/sum(x[2] for x in S)):.2f} px")
