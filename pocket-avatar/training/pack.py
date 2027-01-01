"""For the browser: the painter (one for everybody) and what the reader said about one picture.
python any/pack.py NAME WHO.npz(from film.py) PICTURE OUTDIR -> model.json/.bin, WHO.json/.bin, check.kp, check-N.png"""
import sys,io,json,os; nm,npz,pic,out=sys.argv[1:5]; sys.argv=["x"]; sys.path[:0]=["any","."]
import numpy as np,torch,cv2; from PIL import Image; from anynet import *
os.makedirs(out,exist_ok=True); k=torch.load(f"any/{nm}.pt",weights_only=True,map_location="cpu"); net=Any(**k["cfg"]).to(dev); net.load_state_dict(k["net"]); z=np.load(npz); tt=lambda x:torch.from_numpy(np.ascontiguousarray(x)).float().to(dev).movedim(-1,-3)/255
class File:
    def __init__(s): s.o=[]; s.n=0; s.T={}
    def add(s,b): b+=b"\0"*(-len(b)%16); at=s.n; s.o.append(b); s.n+=len(b); return at
    def put(s,n,v,rows=None):
        a=v.detach().float().cpu().numpy().astype(np.float32); a=a.reshape(rows,*a.shape[-2:]) if rows else a
        if a.size<6000 and not rows: s.T[n]=dict(shape=list(a.shape),at=s.add(a.tobytes())); return
        f=a.reshape(a.shape[0],-1); q=np.abs(f).max(1)+1e-9; best=q/127; err=np.full(len(q),np.inf)
        for r in np.linspace(.5,1,21): t=(q*r/127)[:,None]; e=((np.clip(np.round(f/t),-127,127)*t-f)**2).sum(1); w=e<err; err[w]=e[w]; best[w]=t[w,0]
        s.T[n]=dict(shape=list(a.shape),scale=s.add(best.astype("<f4").tobytes()),at=s.add(np.clip(np.round(f/best[:,None]),-127,127).astype(np.int8).tobytes()))
    def save(s,name,**m): json.dump(dict(tensors=s.T,**m),open(f"{out}/{name}.json","w")); open(f"{out}/{name}.bin","wb").write(b"".join(s.o)); print(name,round(s.n/1e6,2),"MB")
f=File(); [f.put(n,v) for n,v in k["net"].items() if not n.startswith("read.") and n not in("g64","g128")]; f.put("looks",torch.from_numpy(np.load("any/keys.npy"))); f.save("model",cfg=k["cfg"],n=k["n"])
who=os.path.basename(pic)[:-4]; r2=lambda x:F.interpolate(x,scale_factor=2,mode="bicubic",align_corners=False)
with torch.no_grad():
    K=tt(z["K"]); m=net.read(K[None],torch.from_numpy(z["key"])[None].to(dev)); D=[fine(r2(K[:1])),fine(r2(m["two"]))]; f=File(); f.put("firm",torch.tensor([60. if DRAWN else 1.])); [f.put(n,m[n][0]) for n in ("rest","rest1","v")]; [f.put(n,m[n][0],m[n][0].numel()//m[n].shape[-1]//m[n].shape[-2]) for n in ("own","tex","tex2","low","low2","sheet","mouths")]; [f.put(n,m[n][0]) for n in ("keys","cut")]; f.put("maps",m["maps"][0],32); f.put("msure",m["msure"][0],16); f.put("part",m["part"][1][0],8)
    b=io.BytesIO(); Image.fromarray(torch.cat([D[0][0],D[1][0]],2).clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()).save(b,"JPEG",quality=92,subsampling=0); j=b.getvalue(); f.save(who,detail=dict(offset=f.add(j),size=len(j)))
    P=z["P"]; g=P[:,19,1]-P[:,20,1]; ids=[int(np.argmax(g)),int(np.argmin(g)),len(P)//2]; P[ids].astype("<f4").tofile(f"{out}/check.kp"); P.astype("<f4").tofile(f"{out}/{who}.kp"); w=torch.zeros(3,dtype=torch.long,device=dev)
    y=whole(D,w,*net.paint(m,w,torch.from_numpy(P[ids]).to(dev)),r=4).clamp(0,1)
    for i in range(3): Image.fromarray((y[i]*255).round().byte().permute(1,2,0).cpu().numpy()).save(f"{out}/check-{i}.png")
print("moments",ids)
