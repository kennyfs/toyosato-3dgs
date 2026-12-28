import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import av,numpy as np,cv2
V=D3+"/research/osmo360_samples/gh_pyosmogps_CAM_20260201142420_0002_D.OSV"; c=av.open(V); s=c.streams.video[0]; s.codec_context.thread_count=2; it=c.decode(s); fr=[next(it) for _ in range(12)][-1]; print(fr.format.name,"colorspace",fr.colorspace,"range",fr.color_range)
rgb=fr.to_ndarray(format="rgb24").astype(np.float32); y=fr.to_ndarray(format="yuv420p10le"); h=fr.height; y=y.reshape(-1); n=h*h; Y=y[:n].reshape(h,h).astype(np.float32)/4; U=y[n:n+n//4].reshape(h//2,h//2).astype(np.float32)/4-128; W=y[n+n//4:n+n//2].reshape(h//2,h//2).astype(np.float32)/4-128
u=cv2.resize(U,(h,h)); v=cv2.resize(W,(h,h)); m=np.zeros((h,h),bool); m[600:3200,600:3200]=True; flat=m&(cv2.absdiff(u,cv2.blur(u,(9,9)))<1)&(cv2.absdiff(v,cv2.blur(v,(9,9)))<1); print("Y range",Y[m].min(),Y[m].max(),"chroma p95",np.percentile(np.abs(u[m]),95))
for nme,(kr,kb) in {"BT.601":(.299,.114),"BT.709":(.2126,.0722)}.items():
    kg=1-kr-kb
    for rn,(a,b,cc) in {"full":(1,0,1),"limited":(255/219,16,255/224)}.items():
        yy=(Y-b)*a; R=yy+2*(1-kr)*v*cc; B=yy+2*(1-kb)*u*cc; G=(yy-kr*R-kb*B)/kg; o=np.clip(np.stack([R,G,B],-1),0,255); d=(rgb-o)[flat]; print(nme,rn,"mean abs",np.abs(d).mean(0).round(2),"signed",d.mean(0).round(2))
