"""Reads the invented faces: crop, points, eight key looks and moments from real speech. python any/read.py PART PARTS -> any/read/NAME.npz"""
import sys; part,parts=int(sys.argv[1]),int(sys.argv[2]); sys.path[:0]=["any"]; from base import *
M=Moments(); KEY=np.load("any/keys.npy"); mot,sti=sess("motion_extractor"),sess("stitch"); names=[i.name for i in mot.get_outputs()]; n=0; bad={}; t0=time.time()
def deg(b): e=np.exp(b-b.max()); return float((e/e.sum()*np.arange(66)).sum()*3-97.5)
def stitch(s,D): return np.concatenate([sti.run(None,{"kp_s":s.astype(np.float32),"kp_d":d[None].astype(np.float32)})[0] for d in D])
fs=sorted(glob.glob("any/faces/*.jpg"))
for j,f in enumerate(fs):
    if j%parts!=part: continue
    o="any/read/"+os.path.basename(f)[:-4]+".npz"
    if os.path.exists(o): continue
    try:
        im=np.asarray(Image.open(f).convert("RGB")); a=pa.WebAvatar(im,kw); q=dict(zip(names,mot.run(None,{"img256":a.x.astype(np.float32)}))); yaw,pit=deg(q["yaw"][0]),deg(q["pitch"][0])
        if abs(yaw)>28 or abs(pit)>24: raise ValueError("turned away")
        a.know(O({k:O(data=arr(v),shape=arr(np.array(v.shape))) for k,v in q.items()})); R=np.random.default_rng(j); t=a.teeth(); kt=np.asarray(t["kp_t"]).reshape(1,21,3) if t is not None else np.zeros((0,21,3)); ks,D=M.windows(a,3,R,float(R.choice([0,0,.02])))
        D=D[8:]; e=D-D.mean(1,keepdims=True); w=np.abs(e-e.mean(0))[:,[6,12,14,17,19,20,11,13,15,16,18]].sum((1,2)); D=D[R.choice(len(D),12,False,(.4+w/w.mean())/(.4+w/w.mean()).sum())]
        s=float(q["scale"].reshape(-1)[0]); k=ks+s*KEY; k[1:]=stitch(ks,k[1:]); D=stitch(ks,D); img=a.half[0]["img_crop"]
        big=np.asarray(Image.fromarray(img)); np.savez(o,img=big,t=kt.astype(np.float32),s=ks.astype(np.float32),key=k.astype(np.float32),d=D.astype(np.float32),gap=np.float32(a.gap),apart=np.float32(a.apart)); n+=1
    except Exception as e: bad[str(e)[:40]]=bad.get(str(e)[:40],0)+1
    if (n+1)%50==0: print(n,round(time.time()-t0),"s",bad,flush=True)
print("DONE",n,bad)
