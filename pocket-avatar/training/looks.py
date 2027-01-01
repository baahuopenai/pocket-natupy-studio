"""How well the strong network moves a picture: python any/looks.py OUT.jpg PICTURE... -> one row each: the picture, then the eight key looks"""
import sys; out,pics=sys.argv[1],sys.argv[2:]; sys.argv=["x"]; sys.path[:0]=["any","moves","talkinghead","."]
from base import *; import cv2; import ampixa_talkinghead as _at; _at.__path__.append("talkinghead/ampixa_talkinghead"); from draw import look,draw
mot,sti=sess("motion_extractor"),sess("stitch"); rows=[]
for p in pics:
    im=np.asarray(Image.open(p).convert("RGB")); a=pa.WebAvatar(im,kw); q=dict(zip([i.name for i in mot.get_outputs()],mot.run(None,{"img256":a.x.astype(np.float32)}))); a.know(O({k:O(data=arr(v),shape=arr(np.array(v.shape))) for k,v in q.items()})); t=a.teeth(); kt=np.asarray(t["kp_t"]).reshape(1,21,3).astype(np.float32) if t is not None else None
    L=pa.Live(a); L.begin(None,0,arr(np.zeros(0,np.float32)),0); M=Moments(); r=L.accept(arr(M.y[0].ravel()),80,arr(np.ones(80,np.float32)),None,0.0); ks=np.asarray(r["kp_s"]).reshape(-1,21,3)[:1].astype(np.float32)
    key=ks+float(q["scale"].reshape(-1)[0])*np.load("any/keys.npy").astype(np.float32); key[1:]=np.concatenate([sti.run(None,{"kp_s":ks,"kp_d":d[None].astype(np.float32)})[0] for d in key[1:]]); img=a.half[0]["img_crop"]; l,s0=look(img),ks
    if kt is not None: l=look(draw(l,s0,kt)[0]); s0=kt
    K=draw(l,s0,key); rows.append(np.concatenate([cv2.resize(x,(230,230),interpolation=cv2.INTER_AREA) for x in [img,*K]],1)); print(os.path.basename(p),"teeth added" if kt is not None else "",flush=True)
cv2.imwrite(out,cv2.cvtColor(np.concatenate(rows),cv2.COLOR_RGB2BGR))
