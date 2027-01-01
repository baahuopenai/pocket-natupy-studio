"""A face for phones. One invented person, so everything about the looks can be learnt by heart: a picture depends on 63 numbers only
(the control points). A very small network says for every spot where in the two portraits it comes from; their pixels are fetched there.
It also paints what no portrait shows (teeth, half-closed lids, soft light), at half size. About 2 billion multiplications a picture
instead of about 100."""
import math,torch,torch.nn as nn,torch.nn.functional as F
dev="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; torch.backends.cudnn.benchmark=True
def fetch(T,p): # T B|1,C,H,W ; p B,2,h,w in -1..1 (edge to edge). Own version: its way back runs on this chip
    B,C,H,W=T.shape; x=((p[:,0]+1)*W/2-.5).clamp(0,W-1.001); y=((p[:,1]+1)*H/2-.5).clamp(0,H-1.001); a,b=x.floor(),y.floor(); u,v=(x-a)[:,None],(y-b)[:,None]; at=(b*W+a).long(); n=len(p)
    if B==1: f=T[0].reshape(C,-1); q=lambda o:f[:,(at+o).reshape(-1)].reshape(C,*at.shape).transpose(0,1)
    else: f=T.reshape(B,C,-1); q=lambda o:f.gather(2,(at+o).reshape(n,1,-1).expand(-1,C,-1)).reshape(n,C,*at.shape[1:])
    return (q(0)*(1-u)+q(1)*u)*(1-v)+(q(W)*(1-u)+q(W+1)*u)*v
def cells(n): a=(torch.arange(n,device=dev)+.5)*2/n-1; y,x=torch.meshgrid(a,a,indexing="ij"); return torch.stack([x,y])[None]
up=lambda q,k=2:F.interpolate(q,scale_factor=k,mode="bilinear",align_corners=False); act=lambda q:F.leaky_relu(q,.2)
BOX=(([6,12,14,17,19,20],80,56),([11,13,15,16,18],112,36)) # mouth, eyes: their points, and the size in cells of 4 x 4 pixels of the big picture
def corner(kp,b): # first cell of that part, on the grid of 256 x 256
    ids,w,h=BOX[b]; c=kp[:,ids,:2].mean(1); q=lambda v,n:torch.floor((v+1)*128-n/2+.5).clamp(0,256-n); return torch.stack([q(c[:,0],w),q(c[:,1],h)],1),c
def spots(at,w,h,k=1): # places (-1..1) of the cells, or of their k x k parts
    x=(torch.arange(w*k,device=dev)+.5)/k; y=(torch.arange(h*k,device=dev)+.5)/k; return torch.stack([(at[:,:1,None]+x[None,None]).expand(-1,h*k,-1),(at[:,1:,None]+y[None,:,None]).expand(-1,-1,w*k)],1)/128-1
def rim(w,h,k=1): f=lambda n:((torch.arange(n*k,device=dev)+.5)/k).clamp(max=4.)/4; e=lambda n:torch.minimum(f(n),f(n).flip(0)); q=e(h)[:,None]*e(w)[None]; return (q*q*(3-2*q))[None,None] # a part fades out towards its rim
class Part(nn.Module):
    """Mouth or eyes once more, in cells of 4 pixels instead of 8, painted at full size on top."""
    def __init__(s,b,B,T,P):
        super().__init__(); s.b=b; _,s.w,s.h=BOX[b]; c=lambda i,o:nn.Conv2d(i,o,3,1,1); s.own=nn.Parameter(torch.randn(1,8,s.h,s.w)*.1); s.q0=c(B+2*T+10,P); s.q1=c(P,P); s.q2=c(P,P); s.q3=c(P,P); s.q4=c(P,P); s.out=c(P,54); nn.init.zeros_(s.out.bias)
        with torch.no_grad(): s.out.weight*=.05
    def forward(s,kp,h,p,tex,g):
        at,c=corner(kp,s.b); u=spots(at,s.w,s.h); q=fetch(p,u); rel=(u-c[...,None,None])*4; x=torch.cat([fetch(h,u),fetch(tex[:1],q[:,:2]),fetch(tex[1:],q[:,2:]),rel,s.own.expand(len(kp),-1,-1,-1)],1)
        a,b=g[...,None,None].chunk(2,1); x=act(s.q0(x)*(1+a)+b); x=x+s.q2(act(s.q1(x))); x=x+s.q4(act(s.q3(act(x)))); o=s.out(act(x)); return at,F.pixel_shuffle(o[:,:48],4)*.5,o[:,48:52]*.01,o[:,52:]*.5
class Swift(nn.Module):
    def __init__(s,rest,A=48,M=96,B=48,T=24,P=0): # rest: control points of the portraits 1,21,3
        super().__init__(); s.cfg=dict(A=A,M=M,B=B,T=T,P=P); s.P=P; s.register_buffer("rest",rest); s.register_buffer("mid",rest.clone()); s.register_buffer("wide",torch.ones(63)*.03)
        s.near=nn.Parameter(torch.full((21,),math.log(.18))); s.pull=nn.Parameter(torch.zeros(21)); s.still=nn.Parameter(torch.tensor(-4.)); s.tex=nn.Parameter(torch.randn(2,T,256,256)*.1); s.own=nn.Parameter(torch.randn(1,12,64,64)*.1)
        c=lambda i,o,k=3,st=1:nn.Conv2d(i,o,k,st,k//2); s.say=nn.Sequential(nn.Linear(63,128),nn.SiLU(),nn.Linear(128,2*(A+M*4+A+B)))
        s.a0=c(21+3+12,A); s.a1=c(A,A); s.d=c(A,M,3,2); s.m=nn.ModuleList(c(M,M) for _ in range(4)); s.u=c(M,A,1); s.a2=c(A,A); s.a3=c(A,A); s.go=c(A,4); s.b0=c(T*2+A,B); s.b1=c(B,B); s.b2=c(B,B); s.out=c(B,54)
        nn.init.zeros_(s.go.weight); nn.init.zeros_(s.go.bias); s.g64,s.g128=cells(64),cells(128)
        with torch.no_grad(): s.say[2].weight*=.1; s.say[2].bias.zero_(); s.out.weight*=.1; s.out.bias.zero_(); s.out.bias[52]=-1.; s.out.bias[53]=-2.
        if P: s.part=nn.ModuleList(Part(b,B,T,P) for b in (0,1)); s.say2=nn.Linear(128,4*P); nn.init.zeros_(s.say2.weight); nn.init.zeros_(s.say2.bias)
    def forward(s,kp):
        n=len(kp); z=((kp-s.mid).reshape(n,63)/s.wide); g=s.say(z)[...,None,None]; i=[0]
        def film(q): c=q.shape[1]; a,b=g[:,i[0]:i[0]+c],g[:,i[0]+c:i[0]+2*c]; i[0]+=2*c; return q*(1+a)+b
        d2=((s.g64[:,None]-kp[:,:,:2,None,None])**2).sum(2); e=-d2/(2*torch.exp(s.near).view(1,21,1,1)**2); heat=torch.exp(e); w=torch.softmax(torch.cat([e+s.pull.view(1,21,1,1),s.still.expand(n,1,64,64)],1),1)[:,:21]
        mv=(w[:,:,None]*(s.rest-kp)[...,None,None]).sum(1); x=act(film(s.a0(torch.cat([heat,mv*8,s.own.expand(n,-1,-1,-1)],1)))); x=act(s.a1(x)); y=act(film(s.d(x)))
        for k in (0,2): y=y+s.m[k+1](act(film(s.m[k](y)))) if k==0 else y+s.m[k+1](act(film(s.m[k](y))))
        y=act(film(y)); x=act(x+up(s.u(y))); x=x+s.a3(act(film(s.a2(x)))); f=mv[:,:2].repeat(1,2,1,1)+s.go(act(x))*.1; f=up(f)
        p=s.g128.repeat(1,2,1,1)+f; t=torch.cat([fetch(s.tex[:1],p[:,:2]),fetch(s.tex[1:],p[:,2:])],1); h=act(film(s.b0(torch.cat([t,up(act(x))],1)))); h=h+s.b2(act(s.b1(h))); o=s.out(act(h))
        rgb,p,k=torch.sigmoid(F.pixel_shuffle(o[:,:48],4)),p+o[:,48:52]*.02,torch.sigmoid(o[:,52:])
        if s.P: g2=s.say2(s.say[1](s.say[0](z))).chunk(2,1); return rgb,p,k,[q(kp,act(h),p,s.tex,g2[i]) for i,q in enumerate(s.part)]
        return rgb,p,k # colour 512, pointers 128 (-1..1), strengths 128
def close(D,rgb,p,k,part,b): # mouth or eyes of the finished picture, full size
    at,c,dp,dk=part; _,w,h=BOX[b]; u=spots(at,w,h,4); m=rim(w,h,4); p=fetch(p,u)+m*up(dp,4); k=(fetch(k,u)+m*up(dk,4)).clamp(0,1.5); return fetch(rgb,u)+k[:,:1]*fetch(D[:1],p[:,:2])+k[:,1:]*fetch(D[1:],p[:,2:])+m*c
def whole(D,rgb,p,k,parts=()):
    p2,k2=up(p,8),up(k,8); o=up(rgb)+k2[:,:1]*fetch(D[:1],p2[:,:2])+k2[:,1:]*fetch(D[1:],p2[:,2:])
    for b,q in enumerate(parts):
        c=close(D,rgb,p,k,q,b); at=(q[0]*4).long().tolist()
        for i,(x,y) in enumerate(at): o[i,:,y:y+c.shape[2],x:x+c.shape[3]]=c[i]
    return o
def weight(m): # multiplications a picture, in billions
    n=[0]; H=[q.register_forward_hook(lambda q,i,o:n.__setitem__(0,n[0]+q.weight.numel()*o.shape[2]*o.shape[3]) ) for q in m.modules() if isinstance(q,nn.Conv2d)]
    with torch.no_grad(): m(m.rest)
    [h.remove() for h in H]; return n[0]/1e9
