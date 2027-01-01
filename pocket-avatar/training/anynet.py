"""One small model for any picture. READER (once per picture, may take a second): eight looks of a face, drawn once by the makers' strong
network, become maps and numbers. PAINTER (every frame, about 3 billion multiplications): 63 numbers and those maps become the picture.
What swift/net.py learnt by heart for one person, the reader now finds out for everybody."""
import math,sys,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path[:0]=["swift"]; import net as _n; dev=_n.dev
from net import cells,up,act,spots,rim
LIPS,LIDS=[6,12,14,17,19,20],[11,13,15,16,18] # the points that steer lips and lids; where they lie is another matter:
BOX=(([17,18,19,20],80,56),([11,12,13,14,15,16],112,36)) # mouth, eyes: the points round about, and the size in cells of 4 x 4 pixels of the big picture
UPPER=[0,1,2,8,9,10,11,12,13,14,15,16] # points of the upper half of the head
def centre(kp,b): # the middle of mouth or eyes; the eyes lie a fifth of the way from their points down to the mouth
    m=kp[:,BOX[0][0],:2].mean(1); return m if b==0 else (e:=kp[:,BOX[1][0],:2].mean(1))+.21*(m-e)
def corner(kp,b): # first cell of that part, on the grid of 256 x 256
    _,w,h=BOX[b]; c=centre(kp,b); q=lambda v,n:torch.floor((v+1)*128-n/2+.5).clamp(0,256-n); return torch.stack([q(c[:,0],w),q(c[:,1],h)],1),c
def fetch(T,who,p): # T F,C,H,W; who: which of the F for each of the n; p n,2,h,w in -1..1
    f_,C,H,W=(int(q) for q in T.shape); x=((p[:,0]+1)*W/2-.5).clamp(0,W-1.001); y=((p[:,1]+1)*H/2-.5).clamp(0,H-1.001); a,b=x.floor(),y.floor(); u,v=(x-a)[:,None],(y-b)[:,None]; at=(b*W+a).long()+who[:,None,None]*(H*W); f=T.transpose(0,1).reshape(C,-1); q=lambda o:f[:,(at+o).reshape(-1)].reshape(C,*at.shape).transpose(0,1)
    return (q(0)*(1-u)+q(1)*u)*(1-v)+(q(W)*(1-u)+q(W+1)*u)*v
def second(K,key): # the second picture: closed eyes from look 7 (look 1 is squeezed shut and pulls the brows down), a speaking mouth with teeth from look 3, joined across the nose. K F,8,3,h,w; key F,8,21,3 -> picture, its points
    h=int(K.shape[3]); y=(torch.arange(h,device=K.device,dtype=torch.float32)+.5)*2/h-1; a,b=centre(key[:,0],1)[:,1],centre(key[:,0],0)[:,1]; t=torch.sigmoid((y[None]-(a+.42*(b-a))[:,None])/(b-a)[:,None]*20)[:,None,:,None]; k=key[:,3].clone(); k[:,UPPER]=key[:,7,UPPER]; return K[:,7]+t*(K[:,3]-K[:,7]),k
def turn(kp,q): # how the whole head is turned: the 2 x 2 matrix (less one) that leads from places around kp to places around q
    a,b=kp[:,STEADY,:2],q[:,STEADY,:2]; a,b=a-a.mean(1,keepdim=True),b-b.mean(1,keepdim=True); S=a.transpose(1,2)@a; X=b.transpose(1,2)@a; e=.003; u,v,w=S[:,0,0]+e,S[:,0,1],S[:,1,1]+e; I=torch.stack([w,-v,-v,u],1).view(-1,2,2)/(u*w-v*v)[:,None,None]; one=torch.eye(2,device=kp.device)[None]; return (X+e*one)@I-one
STEADY=[0,1,2,3,4,7,8,9] # points that neither lips nor lids move
FIRM=[i for i in range(21) if i not in LIPS] # what does not move with speech
def plain(kp,key0,LIPS=LIPS,FIRM=FIRM): # the lips (or lids) as they would be with the head as in the picture, about their own middle and in sizes of the face: n,18
    a,b=kp[:,FIRM],key0[:,FIRM]; ma,mb=a.mean(1,keepdim=True),b.mean(1,keepdim=True); a,b=a-ma,b-mb; size=b.square().mean((1,2)).sqrt(); e=(.1*size**2*len(FIRM))[:,None,None]*torch.eye(3,device=kp.device); S=a.transpose(1,2)@a+e; X=a.transpose(1,2)@b+e
    c=torch.stack([torch.linalg.cross(S[:,1],S[:,2]),torch.linalg.cross(S[:,2],S[:,0]),torch.linalg.cross(S[:,0],S[:,1])],2); I=c/(S[:,0]*c[:,:,0]).sum(1)[:,None,None]; q=(kp[:,LIPS]-ma)@(I@X); return ((q-q.mean(1,keepdim=True))/size[:,None,None]).reshape(len(kp),-1)
c3=lambda i,o,k=3,st=1:nn.Conv2d(i,o,k,st,k//2)
class Res(nn.Module):
    def __init__(s,n): super().__init__(); s.n=nn.GroupNorm(8,n); s.a,s.b=c3(n,n),c3(n,n); nn.init.zeros_(s.b.weight); nn.init.zeros_(s.b.bias)
    def forward(s,x): return x+s.b(F.silu(s.a(F.silu(s.n(x)))))
class Look(nn.Module): # attention at 16 x 16: every spot sees the whole face
    def __init__(s,n): super().__init__(); s.n=nn.GroupNorm(8,n); s.q=nn.Conv2d(n,3*n,1); s.o=nn.Conv2d(n,n,1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,x): B,C,H,W=x.shape; q,k,v=s.q(s.n(x)).reshape(B,3,4,C//4,H*W).transpose(-1,-2).unbind(1); return x+s.o((torch.softmax(q@k.transpose(-1,-2)/math.sqrt(C//4),-1)@v).transpose(-1,-2).reshape(B,C,H,W))
class Sheet(nn.Module): # once per picture: the mouth of this person in each of the eight looks, a few numbers for every cell, made in the same way for each look
    def __init__(s,S=8,W=48): super().__init__(); s.S=S; s.i=c3(12,W); s.r=Res(W); s.d=c3(W,96,3,2); s.m=nn.Sequential(Res(96),Res(96)); s.u=c3(96,W); s.q=Res(W); s.o=c3(W,S)
    def forward(s,K,key): # -> sharp mouths F,8,3,112,160; their numbers F,8,S,56,80; where each was cut out F,8,2
        f=len(K); n=torch.arange(f*8,device=K.device); _,w,h=BOX[0]; at=corner(key.reshape(f*8,21,3),0)[0]; x=fetch(K.reshape(f*8,*K.shape[2:]),n,spots(at,w,h,2)); y=s.r(s.i(F.pixel_unshuffle(x-.5,2))); y=s.o(F.silu(s.q(y+s.u(up(s.m(s.d(y)))))))
        return x.reshape(f,8,3,2*h,2*w),y.reshape(f,8,s.S,h,w),at.reshape(f,8,2)
class Reader(nn.Module):
    web=False # True: maps are measured outside
    def __init__(s,T,V,looks=8,w=(48,96,160,256,320)):
        super().__init__(); a,b,c,d,e=w; s.T=T; s.i=c3(looks*3*4+21,a); s.r0=Res(a); s.d1=c3(a,b,3,2); s.r1=nn.Sequential(Res(b),Res(b)); s.d2=c3(b,c,3,2); s.r2=nn.Sequential(Res(c),Res(c)); s.d3=c3(c,d,3,2); s.r3=nn.Sequential(Res(d),Res(d)); s.d4=c3(d,e,3,2); s.r4=nn.Sequential(Res(e),Look(e),Res(e),Look(e),Res(e))
        s.u3=c3(e+d,d); s.q3=Res(d); s.u2=c3(d+c,c); s.q2=Res(c); s.own=c3(c,12); s.u1=c3(c+b,b); s.q1=nn.Sequential(Res(b),Res(b)); s.u0=c3(b+a,a); s.q0=nn.Sequential(Res(a),Res(a)); s.tex=c3(a,2*T); s.part=c3(a,16); s.sheet=Sheet(); s.v=nn.Sequential(nn.Linear(e+63,256),nn.SiLU(),nn.Linear(256,V))
    def forward(s,K,key,maps=None,msure=None): # K F,8,3,512,512, key F,8,21,3: the eight looks and their points. On an NVIDIA chip the many layers run in short numbers, twice as fast; what they say is handed on in full ones
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=K.is_cuda): t,o,v,own=s.think(K,rest:=key[:,0])
        t,o,v,own=t.float(),o.float(),v.float(),own.float(); who=torch.arange(len(K),device=K.device)
        two,rest1=second(K,key); mouths,sheet,cut=s.sheet(K,key)
        if maps is None and not s.web: import lips; q=[lips.maps((k*255).round().byte().cpu().numpy(),e.cpu().numpy()) for k,e in zip(K,key)]; maps,msure=(torch.from_numpy(np.stack([x[i] for x in q])).to(K.device) for i in (0,1))
        if DRAWN: # drawn lines show every little unevenness of the measured maps
            for _ in range(2): maps,msure=[F.avg_pool2d(F.pad(q.flatten(0,-3)[:,None],(6,)*4,mode='replicate'),13,1).view_as(q) for q in (maps,msure)]
        return dict(maps=maps,msure=msure,mouths=mouths,sheet=sheet,cut=cut,keys=key,rest=rest,rest1=rest1,two=two,v=v,low=low(K[:,0]),low2=low(two),own=own,tex=t[:,:s.T],tex2=t[:,s.T:],part=[fetch(o[:,8*b:8*b+8],who,spots(corner(rest,b)[0],BOX[b][1],BOX[b][2])) for b in (0,1)])
    def think(s,K,rest):
        n=len(K); g=cells(256); heat=torch.exp(-((g[:,None]-rest[:,:,:2,None,None])**2).sum(2)/(2*.05**2)); x=F.pixel_unshuffle((K-K.mean((3,4),keepdim=True)*0-.5).reshape(n,-1,512,512),2); a=s.r0(s.i(torch.cat([x,heat],1))); b=s.r1(s.d1(a)); c=s.r2(s.d2(b)); d=s.r3(s.d3(c)); e=s.r4(s.d4(d)); v=s.v(torch.cat([e.mean((2,3)),(rest-rest.mean(1,keepdim=True)).flatten(1)],1))
        d=s.q3(F.silu(s.u3(torch.cat([up(e),d],1)))); c2=s.q2(F.silu(s.u2(torch.cat([up(d),c],1)))); b=s.q1(F.silu(s.u1(torch.cat([up(c2),b],1)))); a=s.q0(F.silu(s.u0(torch.cat([up(b),a],1)))); return s.tex(a),s.part(a),v,s.own(c2)
class Part(nn.Module): # mouth or eyes once more, in cells of 4 of the 1024 pixels, painted 2 x 2 in each
    def __init__(s,b,B,T,P):
        super().__init__(); s.b=b; _,s.w,s.h=BOX[b]; s.q0=c3(B+2*T+10,P); s.q1=c3(P,P); s.q2=c3(P,P); s.q3=c3(P,P); s.q4=c3(P,P); s.out=c3(P,18); nn.init.zeros_(s.out.bias); s.fit=nn.Sequential(nn.Linear(45,48),nn.SiLU(),nn.Linear(48,2)); s.sure=nn.Parameter(torch.tensor([.55,8.])) # fit: how open each of the two eyes is taken from the picture, told from the lids alone
        x,y=torch.arange(s.w)+.5-s.w/2,torch.arange(s.h)+.5-s.h/2; b_=torch.exp(-(x/40)**4)[None]*torch.exp(-(y/12)**4)[:,None]; s.register_buffer("side",torch.stack([b_*torch.sigmoid(-x/3)[None],b_*torch.sigmoid(x/3)[None]])[None],persistent=False)
        with torch.no_grad(): s.out.weight*=.05; s.fit[2].weight*=.1; s.fit[2].bias.zero_()
    def forward(s,m,who,kp,h,p,g,k):
        at,c=corner(kp,s.b); u=spots(at,s.w,s.h); n=torch.arange(len(kp),device=kp.device); q=fetch(p,n,u); rel=(u-c[...,None,None])*4; x=torch.cat([fetch(h,n,u),fetch(m["tex"],who,q[:,:2]),fetch(m["tex2"],who,q[:,2:]),rel,m["part"][s.b][who]],1)
        a,b=g[...,None,None].chunk(2,1); x=act(s.q0(x)*(1+a)+b); x=x+s.q2(act(s.q1(x))); x=x+s.q4(act(s.q3(act(x)))); o=s.out(act(x)); key=m["keys"][who]; l=lambda q:plain(q,key[:,0],LIDS,STEADY); a,r0,r3=l(kp),l(key[:,0]),l(key[:,3]); d=r3-r0; far=((a-r0)*d).sum(1,keepdim=True)/((d*d).sum(1,keepdim=True)+1e-6)
        s.open=s.fit(torch.cat([a*5,(a-r0)*15,d*15],1))*4-(far-s.sure[0])*s.sure[1]; dk=o[:,16:]*.5; k0=fetch(k[:,:1],n,u)
        if DRAWN: return at,F.pixel_shuffle(o[:,:12],2)*0,o[:,12:16]*0,o[:,16:]*0 # drawn: told for the picture as a whole, see blink()
        dk=torch.cat([dk[:,:1]+(s.side*(torch.sigmoid(s.open*4)[...,None,None]-k0)).sum(1,keepdim=True),dk[:,1:]],1); return at,F.pixel_shuffle(o[:,:12],2)*.5,o[:,12:16]*.01,dk # an eye is either the open one of the picture or the shut one of the second
EYES2=([11,12,13],[14,15,16]) # the points of either eye
LOOKS=[0,1,2,3,4,5,6,7,5,2,3] # the eight, each bent to fit; then the teeth of the two talking mouths, look 5 and look 2, held still with the skull, and those of look 3 held still with the jaw: teeth do not squeeze when a mouth is half open, the lip slides over them
def grown(own,old): # weights of a smaller mouth put into the larger one: what is new starts at nothing
    out={}
    for a,q in old.items():
        if a in own and own[a].shape!=q.shape and q.dim()==own[a].dim() and all(i<=j for i,j in zip(q.shape,own[a].shape)): n=torch.zeros(own[a].shape,dtype=q.dtype); n[tuple(slice(0,i) for i in q.shape)]=q.cpu(); q=n
        out[a]=q
    return out
DRAWN='DRAWN' in __import__('os').environ # drawn characters: the whole mouth from one picture at a time, only the four clean ones, and no teeth held in place
class Mouth(nn.Module): # puts the mouth together from this person's eight sharp ones: for every spot, which of them, and from where. 80 x 56 cells of 2 x 2, with a second look at half the size
    def __init__(s,B,V,S=8,P=64,Q=128):
        super().__init__(); _,s.w,s.h=BOX[0]; s.P,s.Q,s.S=P,Q,S; s.say=nn.Sequential(nn.Linear(63+18+V+8,160),nn.SiLU(),nn.Linear(160,160),nn.SiLU()); s.film=nn.Linear(160,2*(P+Q+Q+P)); s.like=nn.Parameter(torch.tensor(1.)); s.q0=c3(B+2+11*S,P); s.q1=c3(P,P); s.d=c3(P,Q,3,2); s.m=nn.ModuleList(c3(Q,Q) for _ in range(4)); s.u=c3(Q,P,1); s.q2=c3(P,P); s.q3=c3(P,P); s.out=c3(P,84); s.fit=nn.Sequential(nn.Linear(54,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1)); s.sure=nn.Parameter(torch.tensor(3.)); s.register_buffer("over",4*torch.exp(-(((torch.arange(s.w)+.5-s.w/2)/22)[None]**2+((torch.arange(s.h)+.5-s.h/2)/15)[:,None]**2)**2)[None,None],persistent=False) # lips and teeth are this painter's; the skin around them is the picture itself
        s.also=nn.Parameter(torch.tensor([-1.,-1.,-3.])) # fit: which of the eight, told from the lips alone; also: how much less the held teeth are wanted than the look they come from
        with torch.no_grad(): s.film.weight*=.1; s.film.bias.zero_(); s.out.weight*=.1; s.out.bias.zero_(); s.out.bias[60:64]=1.; s.fit[4].weight*=.1; s.fit[4].bias.zero_()
    def forward(s,m,who,kp,h,off,lips,near,pull,still,p0,k0):
        at,c=corner(kp,0); u=spots(at,s.w,s.h); N=len(kp); n=torch.arange(N,device=kp.device); key=m["keys"][who]
        e=-((u[:,None]-kp[:,:,:2,None,None])**2).sum(2)/(2*torch.exp(near).view(1,21,1,1)**2); w=torch.softmax(torch.cat([e+pull.view(1,21,1,1),still.expand(N,1,s.h,s.w)],1),1)[:,:21]; far=u*w.sum(1,keepdim=True)-torch.einsum("nkhw,nka->nahw",w,kp[:,:,:2])
        two=who.repeat_interleave(8)*8+torch.arange(8,device=kp.device).repeat(N); T=turn(kp.repeat_interleave(8,0),key.reshape(N*8,21,3)).view(N,8,2,2); go=torch.einsum("nkhw,nika->niahw",w,key[...,:2]-kp[:,None,:,:2])+torch.einsum("niab,nbhw->niahw",T,far) # where the spot lies in each of the eight
        size=torch.tensor([s.w,s.h],device=kp.device,dtype=u.dtype).view(1,2,1,1); top,sum_=go*.1,.1 # better: where it lies in look 0 and look 3 is known from the picture as a whole, and from there the measured maps of this person lead to all eight
        for r_,look in ((0,0),(1,3)): x_=fetch(p0[:,2*r_:2*r_+2],n,u); at_=((x_+1)*128-m["cut"][who,look][...,None,None])/size*2-1; w_=(fetch(m["msure"][:,r_],who,at_)**2*(.15+fetch(k0[:,r_:r_+1],n,u)))[:,:,None]; top=top+w_*(x_[:,None]-u[:,None]+fetch(m["maps"][:,r_].flatten(1,2),who,at_).reshape(N,8,2,s.h,s.w)); sum_=sum_+w_
        go=top/sum_
        def still_(j,a,b): v=u[...,a:b,28:52].mean((2,3),keepdim=True); return go[:,j][...,a:b,28:52].mean((2,3),keepdim=True)+torch.einsum("nab,nbhw->nahw",T[:,j],u-v)
        go=torch.cat([go,torch.stack([still_(5,8,16),still_(2,8,16),still_(3,42,50)],1)],1); two=(who[:,None]*8+torch.tensor(LOOKS,device=kp.device)).flatten()
        wh=torch.tensor([s.w,s.h],device=kp.device,dtype=u.dtype).view(1,1,2,1,1); put=lambda q:((q+1)*128-m["cut"][who][:,LOOKS][...,None,None])/wh*2-1; f=fetch(m["sheet"].flatten(0,1),two,put(u[:,None]+go).flatten(0,1)).reshape(N,11*s.S,s.h,s.w)
        r=lambda q:(v:=q[...,LIPS,:]-q.mean(-2,keepdim=True))-v.mean(-2,keepdim=True); like=-((r(key)-r(kp[:,None]))**2).sum((2,3))*400*F.softplus(s.like); key0=key[:,0]; l0=plain(kp,key0); l8=plain(key.flatten(0,1),key0.repeat_interleave(8,0)).reshape(N,8,18); d_=l0[:,None]-l8; fit=s.best=s.fit(torch.cat([l0[:,None].expand(-1,8,-1)*5,l8*5,d_*15],2))[...,0]*4-(d_**2).sum(2)*100*F.softplus(s.sure); fit=fit-(torch.tensor([0,30,0,30,0,0,30,30.],device=fit.device) if DRAWN else 0); fit=fit-fit.amax(1,keepdim=True); fit=torch.cat([fit,fit[:,LOOKS[8:]]+s.also-(9 if DRAWN else 0)],1); x=torch.cat([fetch(h,n,u),(u-c[...,None,None])*4,f],1); g=s.film(s.say(torch.cat([off,lips,m["v"][who],like],1)))[...,None,None]; i=[0]
        def film(q): c=q.shape[1]; a,b=g[:,i[0]:i[0]+c],g[:,i[0]+c:i[0]+2*c]; i[0]+=2*c; return q*(1+a)+b
        x=act(film(s.q0(x))); x=x+s.q1(x); y=act(film(s.d(act(x)))); y=y+s.m[1](act(s.m[0](y))); y=act(film(y)); y=y+s.m[3](act(s.m[2](y))); x=act(film(x+up(s.u(act(y))))); x=x+s.q3(act(s.q2(x))); o=s.out(act(x))*(torch.cat([torch.zeros(60),torch.ones(4),torch.zeros(20)]).to(x).view(1,-1,1,1) if DRAWN else 1)
        go=(go+torch.cat([o[:,:16],o[:,64:70]],1).reshape(N,11,2,s.h,s.w)*.05); s.went=u[:,None]+go; p=spots(at,s.w,s.h,2)[:,None]+up(go.flatten(0,1)).reshape(N,11,2,2*s.h,2*s.w); a=s.took=torch.softmax((60 if DRAWN else 1)*(F.pixel_shuffle(torch.cat([o[:,16:48],o[:,70:82]],1),2)*(0 if DRAWN else 4)+fit[...,None,None]),1); q=fetch(m["mouths"].flatten(0,1),two,put(p).flatten(0,1)).reshape(N,11,3,2*s.h,2*s.w)
        s.eight=q; none=o[:,:4]*0; return at,(a[:,:,None]*q).sum(1)*(1+up(o[:,82:83])*.5)+F.pixel_shuffle(o[:,48:60],2)*.3,torch.sigmoid(up(o[:,60:64].mean(1,keepdim=True)+s.over*(15 if DRAWN else 1))),none,none[:,:2]
def blink(u,kp,key,a): # drawn characters: above the nose all of the first picture; in a blink both eyes, as large as they are far apart, from the second
    l=lambda q:plain(q,key[:,0],LIDS,STEADY); r0=l(key[:,0]); d=l(key[:,3])-r0; shut=torch.sigmoid((((l(kp)-r0)*d).sum(1)/((d*d).sum(1)+1e-6)-.35)*3000)[:,None,None]; e=[kp[:,q,:2].mean(1) for q in EYES2]; D=(e[1]-e[0]).norm(dim=1)[:,None,None]; mid=(e[0]+e[1])/2; low=kp[:,BOX[0][0],1].mean(1); x,y=u[:,0],u[:,1]
    near=torch.stack([1-(((x-c[:,0,None,None]-w*D)/(.42*D))**4+((y-c[:,1,None,None]-.12*D)/(.55*D))**4) for c,w in zip(e,(.08,-.08))]).amax(0); eye=1-shut*torch.sigmoid(near*16); t=torch.sigmoid((y-(mid[:,1]+.62*(low-mid[:,1]))[:,None,None])/(low-mid[:,1])[:,None,None]*20); return (eye*(1-t)+a[:,0]*t)[:,None]
class Any(nn.Module):
    def __init__(s,A=48,M=96,B=48,T=24,P=48,V=64):
        super().__init__(); s.cfg=dict(A=A,M=M,B=B,T=T,P=P,V=V); s.read=Reader(T,V); s.register_buffer("wide",torch.ones(63)*.03)
        s.near=nn.Parameter(torch.full((21,),math.log(.18))); s.pull=nn.Parameter(torch.zeros(21)); s.still=nn.Parameter(torch.tensor(-4.)); s.say=nn.Sequential(nn.Linear(63+V+33,160),nn.SiLU(),nn.Linear(160,160),nn.SiLU()); s.film=nn.Linear(160,2*(A+M*4+A+B)); s.film2=nn.Linear(160,4*P)
        s.a0=c3(21+3+12+3,A); s.a1=c3(A,A); s.d=c3(A,M,3,2); s.m=nn.ModuleList(c3(M,M) for _ in range(4)); s.u=c3(M,A,1); s.a2=c3(A,A); s.a3=c3(A,A); s.go=c3(A,4); s.b0=c3(T*2+A+6,B); s.b1=c3(B,B); s.b2=c3(B,B); s.out=c3(B,55); s.part=nn.ModuleList([nn.Identity(),Part(1,B,T,P)]); s.mouth=Mouth(B,V); nn.init.zeros_(s.go.weight); nn.init.zeros_(s.go.bias); s.g64,s.g128=cells(64),cells(128)
        with torch.no_grad():
            for q in (s.film,s.film2): q.weight*=.1; q.bias.zero_()
            s.out.weight*=.1; s.out.bias.zero_(); s.out.bias[52]=-1.; s.out.bias[53]=-2.; s.out.bias[54]=2.
    def load_state_dict(s,sd,*a,**k): return super().load_state_dict(grown(s.state_dict(),sd),*a,**k)
    def paint(s,m,who,kp): # m: what the reader said; who: whose picture; kp n,21,3
        n=len(kp); rest=m["rest"][who]; rel=[((q:=(kp-rest)[:,ids])-q.mean(1,keepdim=True)).reshape(n,-1)*50 for ids in (LIPS,LIDS)]; z=s.say(torch.cat([(kp-rest).reshape(n,63)/s.wide,m["v"][who],*rel],1)); # lips and lids once more by themselves, large: the head moves them far more than speech does
        g=s.film(z)[...,None,None]; i=[0]
        def film(q): c=q.shape[1]; a,b=g[:,i[0]:i[0]+c],g[:,i[0]+c:i[0]+2*c]; i[0]+=2*c; return q*(1+a)+b
        d2=((s.g64[:,None]-kp[:,:,:2,None,None])**2).sum(2); e=-d2/(2*torch.exp(s.near).view(1,21,1,1)**2); heat=torch.exp(e); w=torch.softmax(torch.cat([e+s.pull.view(1,21,1,1),s.still.expand(n,1,64,64)],1),1)[:,:21]
        far=s.g64*w.sum(1,keepdim=True)-(w[:,:,None]*kp[:,:,:2,None,None]).sum(1); mv,mv1=(torch.cat([(v:=(w[:,:,None]*(q-kp)[...,None,None]).sum(1))[:,:2]+torch.einsum("nab,nbhw->nahw",turn(kp,q),far),v[:,2:]],1) for q in (rest,m["rest1"][who])); x=act(film(s.a0(torch.cat([heat,mv*8,m["own"][who],mv1*8],1)))); x=act(s.a1(x)); y=act(film(s.d(x)))
        for k in (0,2): y=y+s.m[k+1](act(film(s.m[k](y))))
        y=act(film(y)); x=act(x+up(s.u(y))); x=x+s.a3(act(film(s.a2(x)))); f=up(torch.cat([mv[:,:2],mv1[:,:2]],1)+s.go(act(x))*.1)
        p=s.g128.repeat(1,2,1,1)+f; c,c2=fetch(m["low"],who,p[:,:2]),fetch(m["low2"],who,p[:,2:]); t=torch.cat([fetch(m["tex"],who,p[:,:2]),fetch(m["tex2"],who,p[:,2:]),c-.5,c2-.5],1); h=act(film(s.b0(torch.cat([t,up(act(x))],1)))); h=h+s.b2(act(s.b1(h))); o=s.out(act(h))
        a=blink(s.g128,kp,m["keys"][who],torch.sigmoid(o[:,54:]*3)) if DRAWN else torch.sigmoid(o[:,54:]); rgb,p,k=F.pixel_shuffle(o[:,:48],4)*.5,p+o[:,48:52]*.02,torch.cat([a,1-a],1); g2=s.film2(z).chunk(2,1); return rgb,p,k,[s.mouth(m,who,kp,act(h),(kp-rest).reshape(n,63)/s.wide,rel[0],s.near,s.pull,s.still,p,k),s.part[1](m,who,kp,act(h),p,g2[1],k)]
def close(D,who,rgb,p,k,part,b,r=2): # mouth or eyes of the finished picture; r: 2 for a picture of 512, 4 for 1024
    at,c,*al,dp,dk=part; _,w,h=BOX[b]; n=torch.arange(len(rgb),device=rgb.device); u=spots(at,w,h,r); m=rim(w,h,r); p=fetch(p,n,u)+m*up(dp,r); k=fetch(k[:,:1],n,u)+m*up(dk[:,:1]-dk[:,1:2],r); k=k.clamp(0,1); k=torch.cat([k,1-k],1); o=fetch(rgb,n,u)*(1-m if b==1 else 1)+k[:,:1]*fetch(D[0],who,p[:,:2])+k[:,1:2]*fetch(D[1],who,p[:,2:]); c=up(c,r//2) if r>2 else c; return o+(m*(up(al[0],r//2) if r>2 else al[0])*(c-o) if al else m*c) # the mouth is laid over, the eyes are corrected
def whole(D,who,rgb,p,k,parts,r=2): # r=2: 512, r=4: 1024
    p2,k2=up(p,r*2),up(k,r*2); o=(up(rgb,r//2) if r>2 else rgb)+k2[:,:1]*fetch(D[0],who,p2[:,:2])+k2[:,1:2]*fetch(D[1],who,p2[:,2:])
    for b,q in enumerate(parts):
        c=close(D,who,rgb,p,k,q,b,r); at=(q[0]*r).long().tolist(); o=o.clone()
        for i,(x,y) in enumerate(at): o[i,:,y:y+c.shape[2],x:x+c.shape[3]]=c[i]
    return o
_g=torch.exp(-(torch.arange(-7,8.)**2)/(2*2**2)); _g=(_g/_g.sum()).to(dev)
def blur(q): c=q.shape[1]; q=F.pad(q,(7,)*4,mode="replicate"); return F.conv2d(F.conv2d(q,_g.view(1,1,1,-1).repeat(c,1,1,1),groups=c),_g.view(1,1,-1,1).repeat(c,1,1,1),groups=c)
low=lambda q:blur(F.avg_pool2d(q,q.shape[-1]//256)) # soft light and colour, 256 x 256: taken from the picture too, so that nobody loses the colour of their hair
def fine(q): return q # the picture itself. Until 29 Dec 21:30 colour and fine detail were taken from two places and mixed separately: that left a shadow round moving hair
def weight(f,*a,of=None):
    n=[0]; H=[q.register_forward_hook(lambda q,i,o:n.__setitem__(0,n[0]+q.weight.numel()*o.shape[2]*o.shape[3])) for q in of.modules() if isinstance(q,nn.Conv2d)]
    with torch.no_grad(): f(*a)
    [h.remove() for h in H]; return round(n[0]/1e9,2)
