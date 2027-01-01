"""The makers' strong network draws every invented face: eight key looks and twelve moments; and where each spot of a moment comes from in the first look. python any/draw.py [MAX] -> any/drawn/NAME.npz"""
import sys,os,glob,time,io,zlib,signal,numpy as np,torch,cv2; sys.path[:0]=["talkinghead","any","."]; from gentle import breathe; from ampixa_talkinghead.renderers import TorchRenderer; import onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); dev="cuda" if torch.cuda.is_available() else "mps"; r=TorchRenderer("full",dev); so=ort.SessionOptions(); so.intra_op_num_threads=4; app=ort.InferenceSession("models/web/appearance.onnx",so,providers=["CPUExecutionProvider"]); so2=ort.SessionOptions(); so2.intra_op_num_threads=1; mx=int((sys.argv+["99999"])[1])
def look(im): return torch.from_numpy(app.run(None,{"img256":(cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA).astype(np.float32)/255).transpose(2,0,1)[None]})[0]).to(dev)
def draw(L,s,d):
    out=[]
    with torch.no_grad(),torch.autocast(dev,dtype=torch.float16):
        for i in range(0,len(d),4):
            k=torch.from_numpy(d[i:i+4]).to(dev); o=r.dec(r.warp(L.expand(len(k),-1,-1,-1,-1),torch.from_numpy(s).to(dev).expand(len(k),-1,-1),k)); out.append((o.float().clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu().numpy()); breathe()
    return np.concatenate(out)
from flow import path
def have(d,b): # a character that got a second drawing since then is drawn again
    f=f"any/{d}/{b}.npz"
    if not os.path.exists(f): return False
    if not b.startswith("S_"): return True
    z=np.load(f); return "second" in z and bool(z["second"]) or "img2" not in np.load(f"any/read/{b}.npz").files
OPEN=.015 # how much further than in the picture the lips must part before the drawing with the open mouth is used
def pose(z,d): # characters with a second drawing (any/opens.py): open mouths come from that one, closed ones from the first
    L,s=look(z["img"]),z["s"]
    if "img2" in z:
        g=lambda x:x[:,19,1]-x[:,20,1]; w=g(d)-g(z["key"][:1])>OPEN; o=np.zeros((len(d),512,512,3),np.uint8)
        if (~w).any(): o[~w]=draw(L,s,d[~w])
        if w.any(): o[w]=draw(look(z["img2"]),z["s2"],d[w])
        return o
    if len(z["t"]): L=look(draw(L,s,z["t"])[0]); s=z["t"] # a mouth that shows no teeth gets them once
    return draw(L,s,d)
jpg=lambda im:np.frombuffer(cv2.imencode(".jpg",cv2.cvtColor(im,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])[1],np.uint8)
def save(n,z,K,Y):
    F=[path(K[0],y) for y in Y]; q={f"k{i}":jpg(x) for i,x in enumerate(K)}; q.update({f"y{i}":jpg(x) for i,x in enumerate(Y)}); np.savez(f"any/drawn/{n}.npz",second="img2" in z,img=jpg(z["img"]),s=z["s"],key=z["key"],d=z["d"],gap=z["gap"],flow=np.stack([f[0] for f in F]),sure=np.stack([f[1] for f in F]),**q)
def more(n,d,K0,Y,second=False): F=[path(K0,y) for y in Y]; q={f"y{i}":jpg(x) for i,x in enumerate(Y)}; np.savez(f"any/more/{n}.tmp.npz",second=second,d=d,flow=np.stack([f[0] for f in F]),sure=np.stack([f[1] for f in F]),**q); os.replace(f"any/more/{n}.tmp.npz",f"any/more/{n}.npz")
def ring(n,z,r,K0,d,k4,Y): F=[path(K0,y) for y in Y]; q={f"y{i}":jpg(x) for i,x in enumerate(Y)}; np.savez(f"any/ring/{n}.tmp.npz",second="img2" in z,key4=r,k4=jpg(k4),d=d,flow=np.stack([f[0] for f in F]),sure=np.stack([f[1] for f in F]),**q); os.replace(f"any/ring/{n}.tmp.npz",f"any/ring/{n}.npz")
if __name__=="__main__" and os.environ.get("RING"): # look 4 as a round mouth (any/keys2.py), and four round mouths more -> any/ring/NAME.npz
    os.makedirs("any/ring",exist_ok=True); t0=time.time(); n=0; stop=[]; signal.signal(signal.SIGTERM,lambda *_:stop.append(1)); KEY=np.load("any/keys.npy"); OLD=np.load("any/old/keys-g.npy"); MV=np.load("any/ring-move.npy"); sti=ort.InferenceSession("models/web/stitch.onnx",so2,providers=["CPUExecutionProvider"])
    with ThreadPoolExecutor(3) as pool:
        jobs=[]
        for f in sorted(["any/drawn/"+os.path.basename(q) for q in glob.glob("any/read/*.npz" if os.environ.get("BACK") else "any/drawn/*.npz")],key=lambda f:(not os.path.basename(f).startswith('S_'),zlib.crc32(f.encode())),reverse=bool(os.environ.get("BACK"))):
            b=os.path.basename(f)[:-4]
            if have("ring",b): continue
            if stop or time.time()-t0>60*float(os.environ.get("MINUTES","9999")): break
            z=dict(np.load(f"any/read/{b}.npz")); ks=z["key"][:1]; size=float(((z["key"][5]-ks[0])*OLD[5]).sum()/(OLD[5]**2).sum()); R=np.random.default_rng(zlib.crc32(b.encode())); D=np.concatenate([z["d"],z["d2"]]) if "d2" in z else z["d"]; g=(D[:,19,1]-D[:,20,1])-(ks[0,19,1]-ks[0,20,1]); ok=np.where(g<.09)[0]; ok=ok if len(ok)>3 else np.arange(len(D))
            d=np.concatenate([ks+size*KEY[4:5],D[R.choice(ok,4,False)]-size*np.array([.04,.075,.11,.15])[:,None,None]*(.85+.3*R.random((4,1,1)))*MV]).astype(np.float32); d=np.concatenate([sti.run(None,{"kp_s":ks.astype(np.float32),"kp_d":x[None]})[0] for x in d]).astype(np.float32)
            K0=cv2.cvtColor(cv2.imdecode(np.load(f)["k0"],1),cv2.COLOR_BGR2RGB) if os.path.exists(f) else pose(z,ks)[0]; a=pose(z,d); jobs.append(pool.submit(ring,b,z,d[0],K0,d[1:],a[0],a[1:])); n+=1
            while len([j for j in jobs if not j.done()])>6: time.sleep(.05)
            if n in(5,20) or n%200==0: print(n,"faces round",round(time.time()-t0),"s",flush=True)
        [j.result() for j in jobs]
    print("DONE",n,round(time.time()-t0),"s"); sys.exit()
def talk(n,z,key,a): np.savez(f"any/talk/{n}.tmp.npz",second="img2" in z,key=key,k5=jpg(a[0]),k2=jpg(a[1])); os.replace(f"any/talk/{n}.tmp.npz",f"any/talk/{n}.npz")
if __name__=="__main__" and os.environ.get("TALK"): # looks 5 and 2 as talking mouths, half open and a little wider (any/keys3.py) -> any/talk/NAME.npz
    os.makedirs("any/talk",exist_ok=True); t0=time.time(); n=0; stop=[]; signal.signal(signal.SIGTERM,lambda *_:stop.append(1)); KEY=np.load("any/keys.npy"); OLD=np.load("any/old/keys-g.npy"); sti=ort.InferenceSession("models/web/stitch.onnx",so2,providers=["CPUExecutionProvider"])
    with ThreadPoolExecutor(3) as pool:
        jobs=[]
        for f in sorted(glob.glob("any/drawn/*.npz"),key=lambda f:(not os.path.basename(f).startswith('S_'),zlib.crc32(f.encode())*(-1 if os.environ.get('BACK') else 1))):
            b=os.path.basename(f)[:-4]
            if have("talk",b): continue
            if stop or time.time()-t0>60*float(os.environ.get("MINUTES","9999")): break
            z=dict(np.load(f"any/read/{b}.npz")); ks=z["key"][:1]; size=float(((z["key"][5]-ks[0])*OLD[5]).sum()/(OLD[5]**2).sum()); d=(ks+size*KEY[[5,2]]).astype(np.float32); d=np.concatenate([sti.run(None,{"kp_s":ks.astype(np.float32),"kp_d":x[None]})[0] for x in d]).astype(np.float32)
            jobs.append(pool.submit(talk,b,z,d,pose(z,d))); n+=1
            if n in(5,20) or n%200==0: print(n,"faces talk",round(time.time()-t0),"s",flush=True)
        [j.result() for j in jobs]
    print("DONE",n,round(time.time()-t0),"s"); sys.exit()
if __name__=="__main__" and os.environ.get("MORE"): # twelve mouths more for faces that are drawn already (any/mouths.py chose them) -> any/more/NAME.npz
    os.makedirs("any/more",exist_ok=True); t0=time.time(); n=0; stop=[]; signal.signal(signal.SIGTERM,lambda *_:stop.append(1))
    with ThreadPoolExecutor(3) as pool:
        jobs=[]
        for f in sorted(glob.glob("any/drawn/*.npz"),key=lambda f:(not os.path.basename(f).startswith('S_'),zlib.crc32(f.encode()))):
            b=os.path.basename(f)[:-4]
            if have("more",b): continue
            if stop or time.time()-t0>60*float(os.environ.get("MINUTES","9999")): break
            z=dict(np.load(f"any/read/{b}.npz"))
            K0=cv2.cvtColor(cv2.imdecode(np.load(f)["k0"],1),cv2.COLOR_BGR2RGB); jobs.append(pool.submit(more,b,z["d2"],K0,pose(z,z["d2"]),"img2" in z)); n+=1
            while len([j for j in jobs if not j.done()])>6: time.sleep(.05)
            if n==20 or n%200==0: print(n,"faces more",round(time.time()-t0),"s",flush=True)
        [j.result() for j in jobs]
    print("DONE",n,round(time.time()-t0),"s"); sys.exit()
if __name__=="__main__":
    t0=time.time(); n=0; stop=[]; signal.signal(signal.SIGTERM,lambda *_:stop.append(1))
    with ThreadPoolExecutor(3) as pool:
        jobs=[]
        for f in sorted(glob.glob("any/read/*.npz"),key=lambda f:(not os.path.basename(f).startswith('S_'),zlib.crc32(f.encode())*(-1 if os.environ.get('BACK') else 1)))[:mx]:
            b=os.path.basename(f)[:-4]
            if have("drawn",b): continue
            if stop or time.time()-t0>60*float(os.environ.get("MINUTES","9999")): break
            z=dict(np.load(f)); a=pose(z,np.concatenate([z["key"],z["d"]])); jobs.append(pool.submit(save,b,z,a[:8],a[8:])); n+=1
            while len([j for j in jobs if not j.done()])>6: time.sleep(.05)
            if n in(5,20) or n%100==0: print(n,"faces",round(time.time()-t0),"s",flush=True)
        [j.result() for j in jobs]
    print("DONE",n,round(time.time()-t0),"s")
