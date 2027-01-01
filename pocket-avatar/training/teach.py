"""Teaches the one small model for any picture: python any/teach.py HOURS [NAME] (goes on where NAME stopped). Faces kept out of the lessons are the test."""
import sys,os,glob,time,zlib,signal,threading,queue,numpy as np,cv2,torch,torch.nn.functional as F; sys.path[:0]=["any","."]
from anynet import *; from gentle import breathe; from flow import path; from lips import lips8,maps
hours=float(sys.argv[1]); name=(sys.argv+["any"])[2]; FACES,EACH=int(os.environ.get("FACES","2")),int(os.environ.get("EACH","4")); LR=float(os.environ.get("LR","4e-4")); say=lambda *a:print(*a,flush=True); R=np.random.default_rng(int(time.time())); cv2.setNumThreads(1)
held=lambda f:zlib.crc32(os.path.basename(f).encode())%40==0
def files(): a=[f for f in sorted(glob.glob("any/drawn/*.npz")) if os.path.exists(talked(f))]; return [f for f in a if not held(f)],sorted(f for f in a if held(f))
rgb8=lambda b:cv2.cvtColor(cv2.imdecode(b,1),cv2.COLOR_BGR2RGB).transpose(2,0,1)
def flow2(f,z,y,tag=""): # the same for the second picture: worked out once per face, kept in any/flow7
    o="any/flow7/"+os.path.basename(f)[:-4]+tag+".npz"
    if not os.path.exists(o):
        K=torch.from_numpy(np.stack([rgb8(z[f"k{i}"]) for i in range(8)]))[None].float(); a=second(K,torch.from_numpy(z["key"])[None])[0][0].round().byte().permute(1,2,0).numpy().copy(); q=[path(a,rgb8(y[f"y{i}"]).transpose(1,2,0).copy()) for i in range(len(y["d"]))]; os.makedirs("any/flow7",exist_ok=True); t=f"{o}.{threading.get_ident()}.npz"; np.savez(t,flow=np.stack([x[0] for x in q]),sure=np.stack([x[1] for x in q])); os.replace(t,o)
    return np.load(o)
extra=lambda f:(lambda m:np.load(m) if os.path.exists(m) else None)("any/more/"+os.path.basename(f))
talked=lambda f:"any/talk/"+os.path.basename(f)
ringed=lambda f:(lambda m:np.load(m) if os.path.exists(m) else None)("any/ring/"+os.path.basename(f))
def face(f,ids): # ids 0-11: the first moments, 12-23: the twelve chosen for the mouth, 24-27: round ones
    z=np.load(f); P=[]; o_=ringed(f)
    for y,tag,q in ((z,"",[i for i in ids if i<12]),(extra(f),".more",[i-12 for i in ids if 11<i<24]),(o_,".ring",[i-24 for i in ids if i>23])):
        if q: z1=flow2(f,z,y,tag); P.append(dict(flow1=z1["flow"][q].astype(np.float32),sure1=z1["sure"][q],d=y["d"][q],Y=np.stack([rgb8(y[f"y{i}"]) for i in q]),flow=y["flow"][q].astype(np.float32),sure=y["sure"][q]))
    K_,key=[rgb8(z[f"k{i}"]) for i in range(8)],z["key"].copy()
    if o_ is not None: K_[4]=rgb8(o_["k4"]); key[4]=o_["key4"]
    t_=np.load(talked(f)); K_[5],K_[2]=rgb8(t_["k5"]),rgb8(t_["k2"]); key[5],key[2]=t_["key"] # looks 5 and 2 are talking mouths since 30 Dec 01:45
    J={k:np.concatenate([p[k] for p in P]) for k in P[0]}; J.update(lips8(K_,key,J["Y"],J["d"])); mp,ms=maps(K_,key); return dict(maps=mp,msure=ms,K=np.stack(K_),s=z["s"][0],key=key,**J)
def batch(L):
    t=lambda k:torch.from_numpy(np.stack([q[k] for q in L])).to(dev); c=lambda k:torch.from_numpy(np.concatenate([q[k] for q in L])).to(dev); return dict(K=t("K").float()/255,s=t("s"),key=t("key"),d=c("d"),Y=c("Y").float()/255,flow=c("flow").permute(0,3,1,2),sure=(c("sure")[:,None].float()/255).sqrt(),flow1=c("flow1").permute(0,3,1,2),sure1=(c("sure1")[:,None].float()/255).sqrt(),maps=t("maps"),msure=t("msure"),off8=c("off8"),sure8=c("sure8"),who=torch.arange(len(L),device=dev).repeat_interleave(torch.tensor([len(q["d"]) for q in L],device=dev)))
todo=queue.Queue(6); train,test=files(); FEW=int(os.environ.get("FEW","0")); train=train[5::130][:FEW] if FEW else train; stop=[0]; ends=[]; signal.signal(signal.SIGTERM,lambda *_:ends.append(1))
def pick(f,G): # open mouths, closing eyes and round lips come more often
    d=np.load(f)["d"]; ids=np.arange(len(d)); w=np.ones(len(d))
    for m,at,k in ((extra(f),12,1.),(ringed(f),24,3.)):
        if m is not None: d=np.concatenate([d,m["d"]]); ids=np.r_[ids,at+np.arange(len(m["d"]))]; w=np.r_[w,np.full(len(m["d"]),k)]
    g=(d[:,19,1]-d[:,20,1])*256; p=w*(1+2*(g>8)+2*((d[:,13,1]-d[:,15,1])*256<6)); return face(f,ids[G.choice(len(d),EACH,False,p/p.sum())])
def feed():
    G=np.random.default_rng(threading.get_ident()%99991)
    while not stop[0]:
        try: todo.put([pick(train[int(G.integers(len(train)))],G) for _ in range(FACES)])
        except Exception as e: say("skipped",str(e)[:80])
net=Any(); net.wide.copy_(torch.from_numpy(np.concatenate([(z["d"]-z["s"]).reshape(-1,63) for z in map(np.load,train[:150])]).std(0)+.003)); n=0
if os.path.exists(f"any/{name}.pt"): k=torch.load(f"any/{name}.pt",weights_only=True,map_location="cpu"); own_=net.state_dict(); raw_=f"any/{name}.raw"; k["net"]=torch.load(raw_,weights_only=True,map_location="cpu") if os.path.exists(raw_) and os.path.getmtime(raw_)>os.path.getmtime(f"any/{name}.pt")-60 else k["net"]; k["net"]=grown(own_,k["net"]); miss=net.load_state_dict({a:q for a,q in k["net"].items() if a in own_ and own_[a].shape==q.shape},strict=False); n=k["n"]; say("goes on from",n,"new parts:",sorted({q.rsplit(".",2)[0] for q in miss.missing_keys})[:6])
MIX=float(os.environ.get("MIX","2")); PICK=float(os.environ.get("PICK",".1")); EYES=float(os.environ.get("EYES",".3")); ONLY=os.environ.get("ONLY","")=="mouth"; net=net.to(dev); ema=Any(**net.cfg).to(dev); ema.load_state_dict(net.state_dict()); mine=[q for a,q in net.named_parameters() if not ONLY or a.startswith(("mouth.","read.sheet."))]; opt=torch.optim.AdamW(mine,LR,betas=(.9,.99),weight_decay=1e-4)
if os.path.exists(f"any/{name}.opt") and len((o_:=torch.load(f"any/{name}.opt",weights_only=True,map_location="cpu"))["param_groups"][0]["params"])==len(mine): [o_["state"][i_].__setitem__(w_,grown({0:q_},{0:o_["state"][i_][w_]})[0]) for i_,q_ in enumerate(mine) if i_ in o_["state"] for w_ in ("exp_avg","exp_avg_sq")]; opt.load_state_dict(o_) #(torch.load(f"any/{name}.opt",weights_only=True,map_location="cpu"))
g=cells(512); g8=cells(128); gx=lambda q:q[...,1:]-q[...,:-1]; gy=lambda q:q[...,1:,:]-q[...,:-1,:]; dif=lambda o,y,w=None:((o-y).abs()*(1 if w is None else w)).mean()+1.5*((gx(o)-gx(y)).abs()*(1 if w is None else w[...,1:])).mean()+1.5*((gy(o)-gy(y)).abs()*(1 if w is None else w[...,1:,:])).mean()
def crisp(o,y,w=None): # as much fine detail in every small place as there should be, wherever exactly it lies: half a pixel beside is fine, blurred is not
    e=lambda q,n:F.avg_pool2d((q-F.avg_pool2d(q,n,1,n//2,count_include_pad=False)).abs().mean(1,keepdim=True),8,4); return sum(((e(o,n)-e(y,n)).abs()*(1 if w is None else F.avg_pool2d(w,8,4))).mean() for n in (3,7))
def care(k,s): # the face counts more than the wall behind it, eyes and lips most
    b=lambda q,r,f:torch.exp(-(((g[:,None]-q[...,:2,None,None])**2).sum(2)/(2*r*r))).amax(1,keepdim=True)*f; e=k[:,[11,12,13,14,15,16],:2]; e=torch.stack([e[:,:3].mean(1),e[:,3:].mean(1)],1)+(centre(k,1)-e.mean(1))[:,None]; e[:,0,0]+=.05; e[:,1,0]-=.05
    return .5+b(k,.16,1.5)+b(e,.07,4)+b(k[:,[17,18,19,20]],.07,5)
def run(m,b): r=m.read(b["K"],b["key"],b["maps"],b["msure"]); return (fine(b["K"][:,0]),fine(r["two"])),m.paint(r,b["who"],b["d"]),r["two"]
def loss(m,b):
    if ONLY: # just the mouth painter and its sheet; everything else stays as it is
        with torch.no_grad(): r=m.read(b["K"],b["key"],b["maps"],b["msure"]); D=(fine(b["K"][:,0]),fine(r["two"]))
        r["mouths"],r["sheet"],r["cut"]=m.read.sheet(b["K"],b["key"]); keep_=[]; h_=m.mouth.register_forward_pre_hook(lambda q,a:keep_.append(a))
        with torch.no_grad(): rgb,p,k,_=m.paint(r,b["who"],b["d"])
        h_.remove(); q=m.mouth(*keep_[0]); return part_loss(D,b,rgb,p,k,q,0)
    D,o,two=run(m,b); rgb,p,k,parts=o; who,y=b["who"],b["Y"]; w=care(b["d"],b["s"]); w4=F.avg_pool2d(w,4); pt=g8+b["flow"]/256; s0,s1=b["sure"],b["sure1"]; pt1=g8+b["flow1"]/256; a=torch.sigmoid((s1-s0-.2)*20); k0,k1=1-a,a; sure=torch.maximum(s0*k0,s1*k1); det=up(k0,4)*fetch(D[0],who,up(pt,4))+up(k1,4)*fetch(D[1],who,up(pt1,4)) # the open-mouth look where only it can show the spot
    l=.7*((rgb-(y-det)).abs()*up(sure,4)*w).mean()+60*((p[:,:2]-pt).abs()*s0*w4).mean()+30*((p[:,2:]-pt1).abs()*s1*w4).mean()+.6*((k[:,:1]-k0).abs()*sure*w4).mean()
    pk,pp=up(k,4),up(p,4); o=rgb+pk[:,:1]*fetch(D[0],who,pp[:,:2])+pk[:,1:2]*fetch(D[1],who,pp[:,2:]); l=l+1.5*dif(o,y,w)+2*crisp(o,y,w)
    for i,q in enumerate(parts): l=l+part_loss(D,b,rgb,p,k,q,i)
    return l
fits,lids_=[],[]
def part_loss(D,b,rgb,p,k,q,i):
    who,y=b["who"],b["Y"]; n=torch.arange(len(y),device=dev); _,ww,hh=BOX[i]; c=close(D,who,rgb,p,k,q,i); t=fetch(y,n,spots(q[0],ww,hh,2)); l=(3,2)[i]*dif(c,t)+(8,5)[i]*crisp(c,t)
    if i==0: # the mouth put together from the eight must be good by itself, most of all at the lips; and where a spot comes from is known for two of the eight: the first look, and look 3 (the mouth of the second picture)
        u=(spots(torch.zeros(1,2,device=dev),ww,hh,2)+1)*128/torch.tensor([ww,hh],device=dev).view(1,2,1,1)-.5; near=1+4*torch.exp(-((u*torch.tensor([3.,4.2],device=dev).view(1,2,1,1))**2).sum(1,keepdim=True)); l=l+1.5*dif(q[1],t,near)+3*crisp(q[1],t,near)+2*((F.avg_pool2d(q[1],8)-F.avg_pool2d(t,8)).abs()*F.avg_pool2d(near,8)).mean()+1.5*dif(c,t,near)
        # every one of the choices is judged by itself where it is used: laying two over each other does not pay, picking the right one does. Judged by its shape, and it may be lighter or darker as a whole: teeth lie in the shade when a mouth is half open, and a dull lip must not count as nearer than bright teeth
        q8=net.mouth.eight; t8=t[:,None].expand_as(q8); bx=lambda x,w_=5:F.avg_pool2d(x.flatten(0,1),w_,1,w_//2,count_include_pad=False).reshape(x.shape); g8=((bx((q8*t8).mean(2,keepdim=True).detach(),9)+.002)/(bx((q8*q8).mean(2,keepdim=True).detach(),9)+.002)).clamp(.35,1.15); d8=g8*q8-t8; e8=d8.abs().mean(2)+(d8-bx(d8)).abs().mean(2); e_=bx(e8[:,:,None])[:,:,0]
        l=l+MIX*.7*(net.mouth.took*(e8+e_)*near).sum(1).mean(); e_=e_.detach(); best=e_.argmin(1,keepdim=True); bad=(((net.mouth.took.detach()*e_).sum(1,keepdim=True)-e_.amin(1,keepdim=True))/.03).clamp(0,1); l=l-PICK*(torch.log(torch.gather(net.mouth.took,1,best)+1e-6)*bad*near).mean() # and where it chose badly it is told which one would have been right: a choice that is rare gets no practice otherwise
        m_=((d8.abs().mean(2)+(d8-bx(d8)).abs().mean(2))*near**2).sum((2,3)).detach()[:,:8]/(near**2).sum((2,3)); m_=(m_-m_.amin(1,keepdim=True))/.01; f_=net.mouth.best; l=l+.3*((torch.softmax(f_,1)*m_).sum(1)+F.cross_entropy(f_,torch.softmax(-m_*4,1),reduction="none")*.5).mean(); fits.append(float((torch.softmax(f_.detach(),1)*m_).sum(1).mean())) # the one look that fits best as a whole is learnt from the lips alone
        g8_=F.avg_pool2d(near,2)[:,None]; l=l+22*((net.mouth.went[:,:8]-(spots(q[0],ww,hh)[:,None]+b["off8"])).abs()*b["sure8"][:,:,None]*g8_).mean((0,2,3,4)).sum() # and where every spot lies in each of the eight is known, wherever the pictures show the same thing
    if i==1: # a closing eye: the open one of the picture or the shut one of the second picture, not both on top of each other
        u=spots(q[0],ww,hh,2); m=rim(ww,hh,2); p_=fetch(p,n,u)+m*up(q[-2],2); k_=fetch(k[:,:1],n,u)+m*up(q[-1][:,:1]-q[-1][:,1:2],2); k_=k_.clamp(1e-4,1-1e-4); two_=torch.stack([fetch(D[0],who,p_[:,:2]),fetch(D[1],who,p_[:,2:])],1); d_=two_-t[:,None]; bl=lambda x,w_:F.avg_pool2d(x.flatten(0,1),w_,1,w_//2,count_include_pad=False).reshape(x.shape); e_=d_.abs().mean(2)+(d_-bl(d_,5)).abs().mean(2); e_=bl(e_[:,:,None],7)[:,:,0].detach(); d2_=e_[:,1:]-e_[:,:1]; sd=up(net.part[1].side,2); c_=((e_[:,:,None]*sd[:,None]).sum((3,4))/sd.sum((2,3))[:,None]); c_=(c_[:,1]-c_[:,0])/.01; o_=net.part[1].open; l=l+.3*F.binary_cross_entropy_with_logits(o_,torch.sigmoid(c_*3),weight=c_.abs().clamp(.05,3)); lids_.append(float((torch.sigmoid(o_.detach())-(c_>0).float()).abs().mul(c_.abs()).mean())); l=l+EYES*(-(torch.where(d2_>0,torch.log(k_),torch.log(1-k_)))*(d2_.abs()/.04).clamp(0,1)).mean()
    if HARD: judge.requires_grad_(False); a_,f_=judge[i](c); g_=[x.detach() for x in judge[i](t)[1]]; judge.requires_grad_(True); l=l+HARD*(3,2)[i]*(-a_.mean()+8*sum((x-y_).abs().mean() for x,y_ in zip(f_,g_))); seen[i]=(c.detach(),t)
    return l
class Critic(nn.Module): # looks at a mouth or a pair of eyes and says, patch by patch, drawn by the strong network or by the small one; only used in the lessons
    def __init__(s):
        super().__init__(); sn=nn.utils.parametrizations.spectral_norm; s.l=nn.ModuleList([sn(nn.Conv2d(i,o,4 if t>1 else 3,t,1)) for i,o,t in ((3,48,2),(48,96,2),(96,160,2),(160,160,1))]); s.o=sn(nn.Conv2d(160,1,3,1,1))
    def forward(s,x):
        x=x*2-1; f=[]
        for q in s.l: x=F.leaky_relu(q(x),.2); f.append(x)
        return s.o(x),f
judge=nn.ModuleList([Critic(),Critic()]).to(dev); jopt=torch.optim.Adam(judge.parameters(),2e-4,betas=(0.,.99)); HARD=float(os.environ.get("HARD",".04")); seen={}
if os.path.exists(f"any/{name}.judge"): q_=torch.load(f"any/{name}.judge",weights_only=True,map_location="cpu"); judge.load_state_dict(q_["net"]); jopt.load_state_dict(q_["opt"])
def lesson2(): # the critic's own lesson, on what the last step drew
    l=0
    for i,(c,t) in seen.items(): l=l+F.relu(1-judge[i](t)[0]).mean()+F.relu(1+judge[i](c)[0]).mean()
    jopt.zero_grad(); l.backward(); jopt.step(); return l.item()/4
L=lambda q:q[...,1:-1,1:-1]*4-q[...,2:,1:-1]-q[...,:-2,1:-1]-q[...,1:-1,2:]-q[...,1:-1,:-2]
def boxes(k): f=lambda i,a,b:(lambda c:(int((c[1]+1)*256-b),int((c[1]+1)*256+b),int((c[0]+1)*256-a),int((c[0]+1)*256+a)))(centre(k[None],i)[0].tolist()); return f(0,60,42),f(1,95,28)
def exam():
    if not test: return 0
    T=test[:24]; E=[[],[],[]]; S=[[],[],[]]; G=[[],[]]; pic=[]
    with torch.no_grad():
        for j,f in enumerate(T):
            d_=np.load(f)["d"]; b=batch([face(f,[int((d_[:,19,1]-d_[:,20,1]).argmax()),int((d_[:,13,1]-d_[:,15,1]).argmin()),4,7])]); D,o,_=run(ema,b); o=whole(D,b["who"],*o).clamp(0,1); y=b["Y"]; breathe()
            for i in range(4):
                (a0,a1,a2,a3),(c0,c1,c2,c3_)=boxes(b["d"][i])
                for e,s,q in zip(E,S,((slice(60,450),slice(80,432)),(slice(a0,a1),slice(a2,a3)),(slice(c0,c1),slice(c2,c3_)))): e.append(((o[i][:,q[0],q[1]]-y[i][:,q[0],q[1]])**2).mean().item()); s.append((L(o[i][:,q[0],q[1]]).abs().mean()/L(y[i][:,q[0],q[1]]).abs().mean()).item())
            if j%3==0 and len(pic)<8: pic.append(torch.cat([y[0],o[0],y[1],o[1]],2)[:,40:472].cpu())
    db=lambda q:round(float(-10*np.log10(q).mean()),1); say("   faces it never saw: face",db(E[0]),"lips",db(E[1]),"eyes",db(E[2]),"dB, fine detail",*(round(100*np.mean(q)) for q in S),"%; widest mouth",db(E[1][0::4]),"dB",round(100*np.mean(S[1][0::4])),"%, narrowest lids",db(E[2][1::4]),"dB",round(100*np.mean(S[2][1::4])),"%"); cv2.imwrite(f"any/{name}-look.jpg",cv2.cvtColor((torch.cat([torch.cat(pic[:len(pic)//2],1),torch.cat(pic[len(pic)//2:len(pic)//2*2],1)],2).permute(1,2,0).numpy()*255).astype(np.uint8),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])
def keep(): torch.save({a:b.cpu() for a,b in net.state_dict().items()},f"any/{name}.raw"); torch.save({"cfg":net.cfg,"n":n,"net":{a:b.cpu() for a,b in ema.state_dict().items()}},f"any/{name}.pt"); torch.save(opt.state_dict(),f"any/{name}.opt"); torch.save(dict(net=judge.state_dict(),opt=jopt.state_dict()),f"any/{name}.judge")
if __name__=="__main__":
    [threading.Thread(target=feed,daemon=True).start() for _ in range(int(os.environ.get("FEED","3")))]; say(len(train),"faces,",len(test),"for the test; painter",weight(net.paint,net.read(torch.zeros(1,8,3,512,512,device=dev),torch.rand(1,8,21,3,device=dev)),torch.zeros(1,dtype=torch.long,device=dev),torch.zeros(1,21,3,device=dev),of=net),"billion"); t0=last=time.time(); n0=n; mean=None; idle=0; breathe()
    while time.time()-t0<hours*3600 and not ends:
        lr=LR*min(1,(n-n0)/200+.02)*(1 if os.environ.get("FLAT") else max(.1,1-(time.time()-t0)/hours/3600)); [q.__setitem__("lr",lr) for q in opt.param_groups]
        _w=time.time(); _b=todo.get(); idle+=time.time()-_w; l=loss(net,batch(_b)); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(mine,1.); opt.step(); n+=1; v=l.item(); cr=lesson2() if HARD else 0; mean=v if mean is None else mean*.98+.02*v
        with torch.no_grad(): f=min(.998,(n-n0+1)/(n-n0+20)); [a.lerp_(b,1-f) for a,b in zip(ema.parameters(),net.parameters())]
        breathe()
        if n-n0 in(100,400) or time.time()-last>600: last=time.time(); say(n,"steps",round((time.time()-t0)/60),"min, loss",round(mean,4),"critic",round(cr,3),"waited for pictures",round(idle),"s, choice worse than best by",round(float(np.mean(fits[-100:])),3),"eyes",round(float(np.mean(lids_[-100:] or [0])),3)); exam(); keep(); train,test=files()
    exam(); keep(); say("DONE",n); stop[0]=1; os._exit(0)
