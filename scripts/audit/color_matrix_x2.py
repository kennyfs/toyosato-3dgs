import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import av,numpy as np,cv2,subprocess,os,glob,sys
D=D3+"/toyosato/s080/raw/insta360_videos/"; print("PyAV",av.__version__)
V=D+[f for f in os.listdir(D) if "_00_086" in f][0]; c=av.open(V); s=c.streams.video[0]; s.codec_context.thread_count=2; c.seek(int(60/s.time_base),stream=s); fr=next(c.decode(s)); print("frame",fr.format.name,"colorspace",fr.colorspace,"range",fr.color_range,"pts",float(fr.pts*fr.time_base))
rgb=fr.to_ndarray(format="rgb24").astype(np.float32); y=fr.to_ndarray(); h=fr.height; print(y.shape,y.dtype); Y=y[:h].astype(np.float32); U=y[h:h+h//4].reshape(h//2,h//2).astype(np.float32)-128; W=y[h+h//4:h+h//2].reshape(h//2,h//2).astype(np.float32)-128
u=cv2.resize(U,(h,h),interpolation=cv2.INTER_LINEAR); v=cv2.resize(W,(h,h),interpolation=cv2.INTER_LINEAR); m=np.zeros((h,h),bool); m[400:2400,400:2400]=True; flat=(cv2.absdiff(u,cv2.blur(u,(9,9)))<1)&(cv2.absdiff(v,cv2.blur(v,(9,9)))<1)&m
for n,(kr,kb) in {"BT.601":(.299,.114),"BT.709":(.2126,.0722)}.items():
    kg=1-kr-kb
    for rn,(a,b,cc) in {"full":(1,0,1),"limited":(255/219,16,255/224)}.items():
        yy=(Y-b)*a; R=yy+2*(1-kr)*v*cc; B=yy+2*(1-kb)*u*cc; G=(yy-kr*R-kb*B)/kg; o=np.clip(np.stack([R,G,B],-1),0,255); e=np.abs(o-rgb)[flat].mean(0); print(n,rn,"mean abs diff to what our pipeline writes",e.round(2))
        if rn=="full": S=o if n=="BT.709" else None; 
        if n=="BT.709" and rn=="full": T=o
d=(T-rgb)[flat]; print("709 minus pipeline, mean R G B",d.mean(0).round(2),"p5",np.percentile(d,5,0).round(1),"p95",np.percentile(d,95,0).round(1))
sat=np.abs(u)+np.abs(v)
for lo,hi in ((0,6),(6,20),(20,60),(60,200)):
    k=flat&(sat>=lo)&(sat<hi); print("chroma",lo,hi,"share %.2f"%(k.sum()/flat.sum()),"shift R G B",(T-rgb)[k].mean(0).round(1),"abs",np.abs(T-rgb)[k].mean(0).round(1))
