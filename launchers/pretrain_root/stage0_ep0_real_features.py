#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-22 04:55 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_ekwv762yh985t1bd6z3tg9shvp · succeeded ─────────────────────────────────────────────

import numpy as np,pandas as pd,ast,time,os
from sklearn.metrics import roc_auc_score
U='/mnt/user-data/uploads/gcd-hosts/';A='research_redesign/scratch/ijcai_audit/ep0_cache/';E='research_redesign/evidence/ijcai_step23_modal/';P_='research_parallel_neurips/experiments/rtx4050_suite/cifar100_cache/'
FILES={'IN100-LT':A+'in100_ep0_dinov2.npz','C100-IR50':P_+'cifar100_ep0_ir50.npz','C100-IR100':P_+'cifar100_ep0_ir100.npz','Cars-IR10':A+'cars_ir10_ep0_dinov2.npz','Aircraft':E+'dr_bacon_air_s0_60ep_lr00/final_features.npz','Herbarium-19':A+'herb19_ep0_dinov2.npz','Aircraft BaCon-lr03':E+'dr_bacon_air_s0_60ep_lr03/final_features.npz'}
l2=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def load(f):
    z=np.load(U+f,allow_pickle=False);g=lambda k:l2(z[k].astype(np.float32)).astype(np.float64)
    return dict(xl=g('x_lab'),yl=z['y_lab'].astype(int),xu=g('x_du'),yu=z['y_du'].astype(int),xt=g('x_test'),yt=z['y_test'].astype(int),K=int(z['num_known']),C=int(z['num_classes']))
def oas(S,n):
    D=len(S);t=np.trace(S);t2=(S*S).sum();return float(np.clip(((1-2/D)*t2+t*t)/((n+1-2/D)*(t2-t*t/D)),.01,.99))
def fit(d,weight='eb',classes=None):   # weight 'eb': (n-1)/(n-1+5) exactly as Tam's SpectralOpenWorldFilter; 'pooled': n-1
    xl,yl=d['xl'],d['yl'];xa=np.vstack([xl,d['xu']]);mu=xa.mean(0);D=xa.shape[1];St=np.cov(xa.T);Sw=np.zeros((D,D));W=dof=0
    for c in (np.unique(yl) if classes is None else classes):
        x=xl[yl==c];n=len(x)
        if n<2: continue
        q=x-x.mean(0);w=(n-1)/(n+4) if weight=='eb' else n-1;Sw+=w/(n-1)*(q.T@q);W+=w;dof+=n-1
    Sw/=W;r=oas(Sw,max(dof,2));Sw=(1-r)*Sw+r*np.trace(Sw)/D*np.eye(D);e,V=np.linalg.eigh(Sw);H=(V/np.sqrt(np.maximum(e,1e-12)))@V.T
    M=H@(St+1e-6*np.trace(St)/D*np.eye(D))@H;g,Q=np.linalg.eigh((M+M.T)/2);o=np.argsort(-g);return dict(mu=mu,H=H,U=Q[:,o],g=np.maximum(g[o],1e-12))
def wiener(x,f):return l2((x-f['mu'])@f['H']@(f['U']*np.maximum(0,1-1/f['g'])**.5)@f['U'].T)
def coords(x,f,r):return (x-f['mu'])@f['H']@f['U'][:,:r]
def stat(X,y,K):R=np.zeros((len(X),K));R[np.arange(len(X)),y]=1;return R.T@X,R.sum(0),R
def LL(X,S,n,lam,ev=True,W=None,tol=1e-2):  # log N(x;mu_c,1+v_c)-log N(x;0,1+lam); W = own weights removed (LOO)
    n=np.asarray(n,float);v=lam/(n[:,None]*lam+1) if ev else np.zeros((len(n),len(lam)));m=v*S if ev else S/np.maximum(n,1e-9)[:,None];p=1/(1+v);X2=X**2
    base=-.5*((X2/(1+lam)).sum(1)+np.log(1+lam).sum());out=-.5*(X2@p.T-2*X@(m*p).T+(m*m*p).sum(1)-np.log(p).sum(1))-base[:,None]
    if W is not None:
        i,c=np.nonzero(W>tol)
        for a in range(0,len(i),200000):
            I,Cc=i[a:a+200000],c[a:a+200000];w=W[I,Cc];nn=np.maximum(n[Cc]-w,0)[:,None];s=S[Cc]-w[:,None]*X[I];vv=lam/(nn*lam+1) if ev else np.zeros_like(s);mm=vv*s if ev else s/np.maximum(nn,1e-9)
            out[I,Cc]=-.5*(((X[I]-mm)**2/(1+vv)).sum(1)+np.log(1+vv).sum(1))-base[I]
    return out
DATA={k:load(f) for k,f in FILES.items()}
rows=[];t=time.time()
for k,d in DATA.items():
    K,yl,yu=d['K'],d['yl'],d['yu'];nl=np.bincount(yl,minlength=K);hi,lo=np.quantile(nl,.67),np.quantile(nl,.33);yc=np.minimum(yu,K-1);kn=yu<K;h=kn&(nl[yc]>=hi);f=kn&(nl[yc]<=lo);nv=~kn
    fe=fit(d,'eb');d['fe']=fe;d['fp']=fit(d,'pooled');sc={}
    cosm=lambda a,b:(b@l2(stat(a,yl,K)[0]).T).max(1)
    sc['RAW cosine']=cosm(d['xl'],d['xu']);sc['PLDA cosine (Tam)']=cosm(wiener(d['xl'],fe),wiener(d['xu'],fe))
    for r in (32,64,128,256):
        for wn,ff in (('eb',fe),('pooled',d['fp'])):
            pl,pu=coords(d['xl'],ff,r),coords(d['xu'],ff,r);lam=np.maximum(ff['g'][:r]-1,1e-3);S,n,R=stat(pl,yl,K)
            for en,e in (('V=0',False),('evid',True)): sc[f'{en} {wn} r{r}']=LL(pu,S,n,lam,e).max(1)
    au=lambda m,s:100*roc_auc_score(np.r_[np.ones(m.sum()),np.zeros(nv.sum())],np.r_[s[m],s[nv]])
    for m,s in sc.items(): rows.append(dict(data=k,score=m,AUROC=au(kn,s),kHead=au(h,s),kFew=au(f,s)))
    dup=(np.abs(d['xt'][:500]-d['xu'][:500]).max(1)<1e-3).mean() if len(d['xt'])==len(d['xu']) else 0
    print(k,'K',K,'C',d['C'],'nL',len(yl),'nU',len(yu),'novel% D_U',round(100*nv.mean(),1),'labelled n min/med/max',nl.min(),np.median(nl),nl.max(),'classes with n<2:',(nl<2).sum(),'Test==D_U rows',dup,'dims g>1',(fe['g']>1).sum(),round(time.time()-t),flush=True)
T0=pd.DataFrame(rows);T0.to_csv('stage0_auroc.csv',index=False)
for c in ('AUROC','kHead','kFew'):print(c);print(T0.pivot(index='score',columns='data',values=c)[list(FILES)].round(1).to_string())

# ── cell 2 · definitions and in-sample calibration (copied from a run that was stopped later, during its loop) ──

import re,warnings;warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
R0='/mnt/user-data/uploads/gcd-hosts/research_redesign/a6000_worktree/sowf_a6000/'
src=open(R0+'ebward_plugin.py').read();src=src[:src.index('class HierarchicalEBProtoLoss')].replace('import torch.nn.functional as F','').replace('import torch.nn as nn','').replace('import torch','')
ns={};exec(src,ns);ebw=ns['eb_ward_merge'];nm={};exec(open(R0+'metrics.py').read(),nm);evalp=nm['evaluate_predictions'];hung=nm['hungarian_match']
d=DATA['Herbarium-19'];print('Herbarium Test vs D_U: all rows equal',np.abs(d['xt']-d['xu']).max()<1e-3,'labels equal',(d['yt']==d['yu']).all())
def loo_own(pl,yl,K,lam,ev):
    S,n,R=stat(pl,yl,K);L=LL(pl,S,n,lam,ev,W=R);return L[np.arange(len(yl)),yl]
def bands(n):return np.digitize(n,np.quantile(n,[.33,.67]),right=True)
def pval(L,own,yl,n):       # rank of l_c among LOO own-class scores of the same size band
    b=bands(n);P=np.zeros_like(L)
    for q in np.unique(b):
        ref=np.sort(own[b[yl]==q]);cs=np.where(b==q)[0];P[:,cs]=np.searchsorted(ref,L[:,cs],side='right')/(len(ref)+1)
    return P
# ---------- calibration
cal=[]
for k,d in DATA.items():
    K,yl,yu=d['K'],d['yl'],d['yu'];nl=np.bincount(yl,minlength=K);hi,lo=np.quantile(nl,.67),np.quantile(nl,.33);yc=np.minimum(yu,K-1);kn=yu<K;h=kn&(nl[yc]>=hi);f=kn&(nl[yc]<=lo);nv=~kn
    for wn in ('fe','fp'):
        for ev in (False,True):
            r=64;ff=d[wn];lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu=coords(d['xl'],ff,r),coords(d['xu'],ff,r);S,n,_=stat(pl,yl,K);L=LL(pu,S,n,lam,ev);own=loo_own(pl,yl,K,lam,ev)
            thr=np.quantile(own,.1);a1=L.max(1)<thr;a2=pval(L,own,yl,n).max(1)<.1
            for cn,rej in (('1 threshold',a1),('size bands',a2)):cal.append(dict(data=k,sw={'fe':'eb','fp':'pooled'}[wn],score='evid' if ev else 'V=0',calib=cn,rej_head=100*rej[h].mean(),rej_few=100*rej[f].mean(),novel_pass=100*(~rej[nv]).mean()))
cal=pd.DataFrame(cal);cal.to_csv('stage0_calibration.csv',index=False)
print(cal.pivot_table(index=['score','sw','calib'],columns='data',values=['rej_few'],sort=False).round(1).to_string());print(cal.pivot_table(index=['score','sw','calib'],columns='data',values=['novel_pass'],sort=False).round(1).to_string())
def met(y,p,C,K,cnt):
    e=evalp(y,p,C,K,cnt);m,_=hung(y,p);nv=y>=K;bad=nv&(m!=y);nk=bad&(m<K);nn=bad&~(m<K);tot=max((m!=y).sum(),1)
    return dict(All=e['micro_all'],Old=e['micro_old'],New=e['micro_new'],mAll=e['macro_all'],kFew=e.get('k_few',np.nan),uFew=e.get('u_few',np.nan),NK=100*nk.sum()/nv.sum(),NN=100*nn.sum()/nv.sum(),NKsh=100*nk.sum()/tot,NNsh=100*nn.sum()/tot)


# ── cell 3 · run_pb1k2gzq8hpjja4bv2x69wcmzd · succeeded ─────────────────────────────────────────────

def cv_own(d,ev=True,rs=(64,),weight='pooled',F=5,seed=0):   # own-class score of each labelled point with Sigma_W, prototypes fitted without its fold
    xl,yl,K=d['xl'],d['yl'],d['K'] if 'K' in d else d['yl'].max()+1;rng=np.random.default_rng(seed);fold=np.zeros(len(yl),int)
    for c in range(K):
        i=rng.permutation(np.where(yl==c)[0]);fold[i]=(np.arange(len(i))+rng.integers(F))%F
    out={(r,e):np.zeros(len(yl)) for r in rs for e in ((True,False) if ev=='both' else (ev,))}
    for q in range(F):
        a=fold!=q;ff=fit(dict(xl=xl[a],yl=yl[a],xu=d['xu']),weight)
        for (r,e),o in out.items():
            lam=np.maximum(ff['g'][:r]-1,1e-3);S,n,_=stat(coords(xl[a],ff,r),yl[a],K);L=LL(coords(xl[~a],ff,r),S,n,lam,e);o[~a]=L[np.arange((~a).sum()),yl[~a]]
    return out
cal=[];
for k,d in DATA.items():
    K,yl,yu=d['K'],d['yl'],d['yu'];nl=np.bincount(yl,minlength=K);hi,lo=np.quantile(nl,.67),np.quantile(nl,.33);yc=np.minimum(yu,K-1);kn=yu<K;h=kn&(nl[yc]>=hi);f=kn&(nl[yc]<=lo);nv=~kn
    d['own']=cv_own(d,'both',(32,64,128));r=64;ff=d['fp'];lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu=coords(d['xl'],ff,r),coords(d['xu'],ff,r);S,n,_=stat(pl,yl,K)
    for ev in (False,True):
        L=LL(pu,S,n,lam,ev);own=d['own'][(r,ev)];thr=np.quantile(own,.1)
        for cn,rej in (('1 threshold',L.max(1)<thr),('size bands',pval(L,own,yl,n).max(1)<.1)):cal.append(dict(data=k,score='evid' if ev else 'V=0',calib='cross-fit '+cn,rej_head=100*rej[h].mean(),rej_few=100*rej[f].mean(),novel_pass=100*(~rej[nv]).mean()))
cal2=pd.DataFrame(cal);cal2.to_csv('stage0_calibration_crossfit.csv',index=False)
for c in ('rej_head','rej_few','novel_pass'):print(c);print(cal2.pivot_table(index=['score','calib'],columns='data',values=c,sort=False).round(1).to_string(),flush=True)
def loop(pl,yl,pu,K,C,lam,own,ev=True,T=1.,eta=.5,it=25,seed=0,fb=True):
    SL,nL,RL=stat(pl,yl,K);L=LL(pu,SL,nL,lam,ev);s=pval(L,own,yl,nL).max(1);A=np.exp((L-L.max(1,keepdims=True))/T);A/=A.sum(1,keepdims=True)
    km=KMeans(C-K,n_init=2,random_state=seed).fit(pu*np.sqrt(lam/(1+lam)),sample_weight=np.maximum(1-s,1e-3));N0=np.zeros((len(pu),C-K));N0[np.arange(len(pu)),km.labels_]=1
    R=np.hstack([A*s[:,None],N0*(1-s)[:,None]])
    for _ in range(it):
        Rf=R.copy()
        if not fb: Rf[:,:K]=0
        n=np.r_[nL,np.zeros(C-K)]+eta*Rf.sum(0);S=np.vstack([SL,np.zeros((C-K,pu.shape[1]))])+eta*(Rf.T@pu)
        pi=(R.sum(0)+1)/(len(pu)+C);l=LL(pu,S,n,lam,ev,W=eta*Rf)/T+np.log(pi);l-=l.max(1,keepdims=True);Rn=np.exp(l);Rn/=Rn.sum(1,keepdims=True);dl=np.abs(Rn-R).sum(1).mean();R=Rn
        if dl<1e-3:break
    return R,S,n
def pick(d,seed=0):
    rng=np.random.default_rng(seed);yl=d['yl'];K=d['K'];pk=np.sort(rng.permutation(K)[:K//2]);mp=np.full(K,-1);mp[pk]=np.arange(len(pk));ot=np.setdiff1d(np.arange(K),pk);mp2=mp.copy();mp2[ot]=len(pk)+np.arange(len(ot))
    lab=np.zeros(len(yl),bool)
    for c in pk:
        i=rng.permutation(np.where(yl==c)[0]);lab[i[:max(2,len(i)//2)]]=1
    q=dict(xl=d['xl'][lab],yl=mp[yl[lab]],K=len(pk),xu=np.vstack([d['xl'][~lab],d['xu']]));xh=d['xl'][~lab];yy=mp2[yl[~lab]];ff=fit(q,'pooled');own=cv_own(q,True,(32,64,128));res=[]
    for r in (32,64,128):
        lam=np.maximum(ff['g'][:r]-1,1e-3);a,b=coords(q['xl'],ff,r),coords(xh,ff,r)
        for T in (1,2,4,8):
            Rr,_,_=loop(a,q['yl'],b,len(pk),K,lam,own[(r,True)],True,T);res.append((evalp(yy,Rr.argmax(1),K,len(pk))['micro_all'],r,T))
    return max(res),res
OUT=[];PK={}
def runall():
    for k in [x for x in DATA if x!='Herbarium-19']+['Herbarium-19']:
        d=DATA[k];t=time.time();K,C,yl,yu,yt=d['K'],d['C'],d['yl'],d['yu'],d['yt'];cnt=np.bincount(np.r_[yl,yu],minlength=C);(b,r,T),allr=pick(d);PK[k]=allr
        fe,ff=d['fe'],d['fp'];lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu,pt=[coords(d[q],ff,r) for q in('xl','xu','xt')];W=[wiener(d[q],fe) for q in('xl','xu','xt')];sq=np.sqrt(lam/(1+lam))
        for sd in (range(3) if K<300 else range(1)):
            def add(m,pU,pT):
                for sp,y,p in (('D_U',yu,pU),('Test',yt,pT)):OUT.append(dict(data=k,seed=sd,method=m,split=sp,**met(y,p,C,K,cnt)))
            for nme,ev,fb in (('loop evid',True,True),('loop V=0',False,True),('loop no Known feedback',True,False)):
                R,S,n=loop(pl,yl,pu,K,C,lam,d['own'][(r,ev)],ev,T,seed=sd,fb=fb);add(nme,R.argmax(1),LL(pt,S,n,lam,ev).argmax(1))
            SL,nL,_=stat(pl,yl,K);own=d['own'][(r,True)];L=LL(pu,SL,nL,lam);rej=pval(L,own,yl,nL).max(1)<.1;p=L.argmax(1);Lt=LL(pt,SL,nL,lam);rt=pval(Lt,own,yl,nL).max(1)<.1;q=Lt.argmax(1)
            if rej.sum()>=C-K:
                km=KMeans(C-K,n_init=3,random_state=sd).fit(pu[rej]*sq);p[rej]=K+km.labels_
                if rt.any():q[rt]=K+km.predict(pt[rt]*sq)
            add('hard split',p,q)
            for sn,(a,u,tt) in (('RAW',(d['xl'],d['xu'],d['xt'])),('PLDA',W),('PLDA-r',(pl*sq,pu*sq,pt*sq))):
                km=KMeans(C,n_init=3,random_state=sd).fit(u);add('KM '+sn,km.labels_,km.predict(tt))
                fine=KMeans(min(len(u),2*C),n_init=3,random_state=sd).fit_predict(u);w=ebw(u,C,xl=a,yl=yl,fine_labels=fine,mode='cap_ward');add('Cap-Ward '+sn,w['pred'],(l2(tt)@w['macro_centroids'].T).argmax(1))
        pd.DataFrame(OUT).to_csv('stage0_loop.csv',index=False);print(k,'chosen r,T',r,T,'hidden-class acc',round(b,1),round(time.time()-t),'s',flush=True)
runall();O=pd.DataFrame(OUT)
for sp in ('D_U','Test'):
    for c in ('All','Old','New','kFew','uFew','NK','NN'):print(sp,c);print(O[O.split==sp].pivot_table(index='method',columns='data',values=c,sort=False).round(1).to_string())

# ── cell 4 · run_r4xb972zapwzn1rn0qzmzr8yq5 · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:

    import multiprocessing as mp
    from threadpoolctl import threadpool_limits
    O=pd.DataFrame(OUT);CH={k:max(v)[1:] for k,v in PK.items()};print(CH)
    def cwinit(d,sd,W):
        K,C=d['K'],d['C'];u=W[1];fine=KMeans(min(len(u),2*C),n_init=3,random_state=sd).fit_predict(u);w=ebw(u,C,xl=W[0],yl=d['yl'],fine_labels=fine,mode='cap_ward')
        M=l2(stat(W[0],d['yl'],K)[0]);G=w['macro_centroids'];anc=np.unique(w['pred'][w['in_anchor']]);mapc=np.full(C,-1);Gp=np.unique(w['pred'])
        # 'pred' indexes groups that hold D_U points; centroid of each from its members + anchors via mean of members
        cen=l2(np.stack([u[w['pred']==g].mean(0) for g in Gp]));mapg={}
        if len(anc):
            a,b=linear_sum_assignment(-(cen[anc]@M.T));mapg={anc[i]:j for i,j in zip(a,b)}
        nx=K
        for g in Gp:
            if g not in mapg: mapg[g]=nx;nx+=1
        return np.array([mapg[g] for g in w['pred']]),nx
    def em(pl,yl,pu,K,C,lam,ev,T,R,eta=.5,it=25):
        SL,nL,_=stat(pl,yl,K);tr=[]
        for _ in range(it):
            Rf=R.copy();n=np.r_[nL,np.zeros(C-K)]+eta*Rf.sum(0);S=np.vstack([SL,np.zeros((C-K,pu.shape[1]))])+eta*(Rf.T@pu)
            pi=(R.sum(0)+1)/(len(pu)+C);l=LL(pu,S,n,lam,ev,W=eta*Rf)/T+np.log(pi);l-=l.max(1,keepdims=True);Rn=np.exp(l);Rn/=Rn.sum(1,keepdims=True);dl=np.abs(Rn-R).sum(1).mean();R=Rn;tr.append((R.sum(0).max(),(R.sum(0)<1).sum()))
            if dl<1e-3:break
        return R,S,n,tr
    def job(a):
        k,sd=a
        with threadpool_limits(1):
            d=DATA[k];r,T=CH[k];K,C,yl,yu,yt=d['K'],d['C'],d['yl'],d['yu'],d['yt'];cnt=np.bincount(np.r_[yl,yu],minlength=C);ff=d['fp'];lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu,pt=[coords(d[q],ff,r) for q in('xl','xu','xt')];W=[wiener(d[q],d['fe']) for q in('xl','xu')]
            p0,nx=cwinit(d,sd,W);R0=np.zeros((len(pu),C));R0[np.arange(len(pu)),p0]=1;o=[]
            for nme,ev in (('CW init + loop evid',True),('CW init + loop V=0',False)):
                R,S,n,tr=em(pl,yl,pu,K,C,lam,ev,T,R0)
                for sp,y,p in (('D_U',yu,R.argmax(1)),('Test',yt,LL(pt,S,n,lam,ev).argmax(1))):o.append(dict(data=k,seed=sd,method=nme,split=sp,biggest=tr[-1][0]/len(pu),empty=tr[-1][1],**met(y,p,C,K,cnt)))
            if sd==0:
                for ev in (True,False):
                    R,S,n=loop(pl,yl,pu,K,C,lam,d['own'][(r,ev)],ev,T,seed=0);m=R.sum(0);o.append(dict(data=k,seed=0,method='diag '+('evid' if ev else 'V=0'),split='diag',biggest=m.max()/len(pu),big_is_novel=float(m.argmax()>=K),empty=(m<1).sum()))
            return o
    t=time.time()
    with mp.get_context('fork').Pool(4) as p: res=p.map(job,[(k,s) for k in CH if k!='Herbarium-19' for s in range(3)],chunksize=1)
except Exception:
    __import__("builtins").print("cell 4 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 5 · run_79w3q10nwb2sny0m3dsh7xsqf9 · succeeded ─────────────────────────────────────────────

from concurrent.futures import ThreadPoolExecutor
t=time.time()
with threadpool_limits(1), ThreadPoolExecutor(4) as p: res=list(p.map(job,[(k,s) for k in CH if k!='Herbarium-19' for s in range(3)]))
X=pd.DataFrame([x for y in res for x in y]);X.to_csv('stage0_loop_cwinit.csv',index=False);print(round(time.time()-t),'s');print(X[X.split=='diag'][['data','method','biggest','big_is_novel','empty']].round(3).to_string())
A=pd.concat([O,X[X.split!='diag']]);keep=['Cap-Ward PLDA','loop evid','loop V=0','CW init + loop evid','CW init + loop V=0']
for sp in('D_U','Test'):
    for c in('All','Old','New','kFew','uFew','NK','NN'):print(sp,c);print(A[(A.split==sp)&A.method.isin(keep)].pivot_table(index='method',columns='data',values=c,sort=False).round(1).to_string())

# ── cell 6 · run_hwcsmvxqdmgagrb1qstbehx2vd · succeeded ─────────────────────────────────────────────

d=DATA['Aircraft'];K,C=d['K'],d['C'];ff=d['fp'];cnt=np.bincount(np.r_[d['yl'],d['yu']],minlength=C)
def one(a):
    r,T,ev=a;lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu=coords(d['xl'],ff,r),coords(d['xu'],ff,r);R,S,n=loop(pl,d['yl'],pu,K,C,lam,d['own'][(r,ev)],ev,T,seed=0);p=R.argmax(1);o=np.bincount(p,minlength=C);j=o.argmax()
    return dict(r=r,T=T,score='evid' if ev else 'V=0',All=evalp(d['yu'],p,C,K,cnt)['micro_all'],argmax_top_pct=100*o.max()/len(p),top_is_novel=j>=K,top_soft_mass_pct=100*R[:,j].sum()/len(p),top_n_eff=n[j],mean_max_r=R.max(1).mean())
with threadpool_limits(1),ThreadPoolExecutor(4) as p: G=pd.DataFrame(p.map(one,[(r,T,e) for r in(32,64,128) for T in(1,2,4,8) for e in(True,False)]))
G.to_csv('stage0_aircraft_diagnosis.csv',index=False);print(G.round(2).to_string());print(sorted(PK['Aircraft'],reverse=True)[:6])
A.to_csv('stage0_loop_all.csv',index=False)
for sp in('D_U','Test'):
    q=A[A['split']==sp].pivot_table(index='data',columns='method',values=['All','New','NK','NN','NKsh','NNsh']);print(sp,q[['NKsh','NNsh']].round(0).to_string())

