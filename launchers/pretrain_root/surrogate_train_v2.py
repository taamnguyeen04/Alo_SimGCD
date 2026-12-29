"""CPU stand-in for fine-tuning: two small residual adapters on cached DINOv2 ep0 CLS features, BaCon-style losses.
Tests ideas 1 and 2 BEFORE any GPU run. Not a replacement for real training: no patches, no augmentation, no part features.
Novel labels and Test labels are used only in scoring (and in the arms named 'oracle')."""
import sys,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as F
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
S=open('stage0_ep0_real_features.py').read()
exec(S[:S.index('DATA={k:load')])
exec(S[S.index("R0='/mnt"):S.index("d=DATA['Herbarium-19'];print")]);exec(S[S.index('def loo_own'):S.index('# ---------- calibration')]);exec(S[S.index('def cv_own'):S.index('cal=[];',S.index('def cv_own'))]);exec(S[S.index('def met('):S.index('# ── cell 3')])
T=open('two_ideas_checks.py').read();exec(T[T.index('def cw(d,W,sd)'):T.index('def job2(a)')]);exec(T[T.index('def onepass('):T.index('def gate_s(')])
r=64
def state(d,sd):
    """w(x), Cap-Ward proposal p, prototype verdict z, on the features held in d (labels of D_L only)"""
    d['fe'],d['fp']=fit(d,'eb'),fit(d,'pooled');K,C,yl=d['K'],d['C'],d['yl'];ff=d['fp'];lam=np.maximum(ff['g'][:r]-1,1e-3)
    W=[wiener(d[q],d['fe']) for q in('xl','xu')];p=cw(d,W,sd);pl,pu=coords(d['xl'],ff,r),coords(d['xu'],ff,r);z=onepass(pl,yl,pu,p,K,C,lam)
    SL,nL,_=stat(pl,yl,K);own=cv_own(d,True,(r,),seed=sd)[(r,True)];w=pval(LL(pu,SL,nL,lam,True),own,yl,nL).max(1)
    R=np.zeros((len(pu),C));R[np.arange(len(pu)),p]=1;R[:,:K]=0;n=np.r_[nL,np.zeros(C-K)]+R.sum(0);Sx=np.vstack([SL,np.zeros((C-K,r))])+R.T@pu
    L=LL(pu,Sx,n,lam,True,W=R);L[:,n<1]=-1e9
    return dict(p=p,z=z,w=w,L=L,o=n>=1)
def match_rows(p,cen_old,cen_new,K):   # keep Novel row ids stable between rounds
    a,b=linear_sum_assignment(-(cen_new@cen_old.T));m=np.arange(K+len(cen_new));m[K+a]=K+b;return m[p],m
def softcon(z,m,t=.07):      # z: B x 2 x D unit; m: B x B soft mask, diagonal 1
    B=len(z);f=torch.cat([z[:,0],z[:,1]]);s=f@f.T/t;s=s-s.max(1,keepdim=True)[0].detach();e=1-torch.eye(2*B);M=m.repeat(2,2)*e;lp=s-torch.log((s.exp()*e).sum(1,keepdim=True)+1e-9);return -((M*lp).sum(1)/M.sum(1).clamp_min(1e-9)).mean()
class Ad(nn.Module):
    def __init__(s,D=768,h=256):super().__init__();s.a=nn.Linear(D,h);s.b=nn.Linear(h,D);nn.init.zeros_(s.b.weight);nn.init.zeros_(s.b.bias)
    def forward(s,x):return F.normalize(x+s.b(F.gelu(s.a(x*5))),dim=-1)
class Net(nn.Module):
    def __init__(s,C):super().__init__();s.ce,s.cl=Ad(),Ad();s.h=nn.Parameter(F.normalize(torch.randn(C,768),dim=-1));s.pj=nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,128))
    def logit(s,x):return s.ce(x)@F.normalize(s.h,dim=-1).T
def feats(net,x):
    with torch.no_grad():return net.cl(torch.tensor(x,dtype=torch.float32)).double().numpy()
def qdiag(st,pr,p,z,L,o,K,C,y,K0):
    # label quality of several ways to combine the same parts; acc after Hungarian, NKid = Novel image that receives a Known row id
    lw=np.where(np.arange(C)<K,np.log(st['w']+1e-3)[:,None],np.log(1-st['w']+1e-3)[:,None]);lo=np.where(o,0,-1e9);lp=.5*np.log(pr+1e-12);ll=.5*np.maximum(L,-1e9)/4;an=np.log(.1/C+.9*(np.arange(C)==p[:,None]));out={}
    for n,v in(('capward',None),('doc',lo+lw+lp+ll),('doc_no_w',lo+lp+ll),('doc_no_head',lo+lw+ll),('anchored',lo+lw+lp+ll+an),('proto',None),('head',lp)):
        q=p if n=='capward' else z if n=='proto' else v.argmax(1);m,_=hung(y,q);ok=m==y;nv=y>=K0;out.update({f'{n}|All':100*ok.mean(),f'{n}|New':100*ok[nv].mean(),f'{n}|NKid':100*(q<K)[nv].mean()})
    ag=p==z;ok=hung(y,p)[0]==y;out.update({'agree|All':100*ag.mean(),'agree|acc':100*ok[ag].mean(),'disagree|acc':100*ok[~ag].mean()});return out
def train(d0,mode,sd,epochs=30,every=10,start=5,lr=1e-3,hidden=None,ret=None,ytrue=None,sw=.35,lam_q=.35):
    """hidden: Known classes whose labels leave every loss until epoch `ret`. Returns net, history"""
    torch.manual_seed(sd);rng=np.random.default_rng(sd);K0,C=d0['K'],d0['C'];hist=[]
    def view(hid):
        if hid is None or len(hid)==0:return dict(xl=d0['xl'],yl=d0['yl'],xu=d0['xu'],K=K0,C=C),np.arange(K0),0
        kp=np.setdiff1d(np.arange(K0),hid);mp=np.full(K0,-1);mp[kp]=np.arange(len(kp));h=np.isin(d0['yl'],hid);return dict(xl=d0['xl'][~h],yl=mp[d0['yl'][~h]],xu=np.vstack([d0['xl'][h],d0['xu']]),K=len(kp),C=C),kp,int(h.sum())
    v,kp,nh=view(hidden);net=Net(C);opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4);q=None;cen=None
    for ep in range(epochs):
        if ret is not None and ep==ret:
            # labels come back: hidden classes take the Known rows again. head rows are re-indexed by matching class means, rest stay Novel
            v2,_,_=view(None);H=F.normalize(net.h.detach(),dim=-1);mu=F.normalize(torch.stack([net.ce(torch.tensor(d0['xl'][d0['yl']==c],dtype=torch.float32)).mean(0) for c in range(K0)]).detach(),dim=-1);a,b=linear_sum_assignment(-(mu@H.T).numpy());rest=np.setdiff1d(np.arange(C),b)
            with torch.no_grad():net.h.copy_(H[np.r_[b[np.argsort(a)],rest]])
            opt=torch.optim.AdamW(net.parameters(),lr=lr/3,weight_decay=1e-4);v,nh,q,cen=v2,0,None,None
        K=v['K'];Xl,Xu=[torch.tensor(v[k],dtype=torch.float32) for k in('xl','xu')];Yl=torch.tensor(v['yl']);nl,nu=len(Xl),len(Xu)
        mu=stat(v['xl'],v['yl'],K);res=v['xl']-(mu[0]/np.maximum(mu[1],1)[:,None])[v['yl']];cnt=mu[1][v['yl']];Rs=torch.tensor(res[cnt>1]*np.sqrt(cnt/np.maximum(cnt-1,1))[cnt>1][:,None],dtype=torch.float32)
        noise=lambda x:F.normalize(x+.5*Rs[torch.randint(len(Rs),(len(x),))],dim=-1)
        need=mode.startswith('i1') and ep>=start and (q is None or (ep-start)%every==0)
        if need:
            g=dict(v);g['xl'],g['xu']=feats(net,v['xl']),feats(net,v['xu']);st=state(g,sd);p,z,L,o=st['p'],st['z'],st['L'],st['o']
            c=np.stack([l2(g['xu'][p==j].mean(0)) if (p==j).any() else rng.normal(size=768)*1e-3 for j in range(K,C)])
            with torch.no_grad():pr=F.softmax(net.logit(Xu)/.1,-1).double().numpy()
            if cen is None:        # first round: rows of the head follow the clusters
                with torch.no_grad():hc=np.stack([l2(net.ce(Xu[p==j]).mean(0).double().numpy()) if (p==j).any() else l2(net.h[j].double().numpy()) for j in range(K,C)]);net.h[K:]=torch.tensor(hc,dtype=torch.float32)
                pr=F.softmax(net.logit(Xu).detach()/.1,-1).double().numpy();cen=c
            else:
                _,m=match_rows(p,cen,c,K);inv=np.argsort(m);p,z=m[p],m[z];L=L[:,inv];o=o[inv];cen=c[inv[K:]-K]
            if 'hardcw' in mode:Q=np.zeros_like(pr);Q[np.arange(nu),p]=1;rho=np.ones(nu)
            else:
                lw=np.where(np.arange(C)<K,np.log(st['w']+1e-3)[:,None],np.log(1-st['w']+1e-3)[:,None]);lq=np.where(o,0,-1e9)+lw+.5*np.log(pr+1e-12)+.5*np.maximum(L,-1e9)/4
                if 'noW' in mode:lq=lq-lw
                if 'gate' in mode:
                    gt=np.minimum(1,st['w']/.1);lq=lq-lw;lq[:,:K]+=np.log(gt+1e-3)[:,None];aw=np.where(p<K,.9*gt,.9);lq=lq+np.log((1-aw)[:,None]/C+aw[:,None]*(np.arange(C)==p[:,None]))
                if 'anch' in mode:lq=lq+np.log(.1/C+.9*(np.arange(C)==p[:,None]))          # keep the Cap-Ward proposal inside q
                lq-=lq.max(1,keepdims=True);Q=np.exp(lq);Q/=Q.sum(1,keepdims=True);rho=np.where(p==z,1.,.3)
                if 'norho' in mode:rho[:]=1
                if 'drop' in mode:rho[p!=z]=0
            q,rho=torch.tensor(Q,dtype=torch.float32),torch.tensor(rho,dtype=torch.float32)
            if ytrue is not None and nh==0:mm,_=hung(ytrue,Q.argmax(1));ok=mm==ytrue;hist.append(dict(ep=ep,**qdiag(st,pr,p,z,L,o,K,C,ytrue,K0),q_acc=100*ok.mean(),q_new=100*ok[ytrue>=K0].mean(),q_NK=100*(Q.argmax(1)<K)[ytrue>=K0].mean(),cw_acc=100*(hung(ytrue,p)[0]==ytrue).mean(),w_kn_lt10=100*(st['w']<.1)[ytrue<K0].mean(),w_nv_lt10=100*(st['w']<.1)[ytrue>=K0].mean(),w_nats=np.quantile(np.abs(np.log(st['w']+1e-3)-np.log(1-st['w']+1e-3)),[.25,.5,.75]).tolist(),q_ent=float(-(Q*np.log(Q+1e-12)).sum(1).mean()),live=len(np.unique(Q.argmax(1)))))
        if mode=='oracle' and ep==start:q=F.one_hot(torch.tensor(ytrue),C).float();rho=torch.ones(nu)
        for _ in range(min((nl+nu)//256,25)):      # at most 25 steps per epoch, to keep one run near two minutes
            i,j=torch.randint(nl,(128,)),torch.randint(nu,(128,));x=torch.cat([Xl[i],Xu[j]]);y=Yl[i];x2=torch.cat([noise(x),noise(x)]);lg=net.logit(x2);A,B=lg.chunk(2)
            ce=.5*(F.cross_entropy(A[:128]/.1,y)+F.cross_entropy(B[:128]/.1,y));tt=.07-(.03*min(ep/15,1));dist=-.5*((F.softmax(A.detach()/tt,-1)*F.log_softmax(B/.1,-1)).sum(1).mean()+(F.softmax(B.detach()/tt,-1)*F.log_softmax(A/.1,-1)).sum(1).mean());mp=F.softmax(lg/.1,-1).mean(0);reg=(mp*torch.log(mp+1e-9)).sum()
            loss=(1-sw)*(dist+reg)+sw*ce
            f=F.normalize(net.pj(net.cl(x2)),dim=-1);Z=torch.stack(f.chunk(2),1);eye=torch.eye(256);loss=loss+(1-sw)*softcon(Z,eye,1.)
            sm=(y[:,None]==y[None]).float();sup=softcon(Z[:128],sm)
            if ep<1:loss=loss+sw*sup
            else:
                P=.5*(F.softmax(A.detach()/.1,-1)+F.softmax(B.detach()/.1,-1));wt=torch.ones(256)
                if q is not None and (('cl' in mode) or mode=='oracle'):P=torch.cat([F.one_hot(y,C).float(),q[j]]);wt[128:]=rho[j]
                M=(P@P.T)*wt[:,None]*wt[None];M.fill_diagonal_(1.);loss=loss+.5*sw*sup+.5*sw*softcon(Z,M)
            if mode=='cur' and ep>=start:                       # today's ProtoTail: Known-only fused CE + inline pseudo label at conf 0.7
                loss=loss+ce
                for a,b in((A,B),(B,A)):
                    c_,pp=F.softmax(a[128:].detach()/.1,-1).max(1);k=c_>=.7
                    if k.any():loss=loss+.5*sw*F.cross_entropy(b[128:][k]/.1,pp[k])
            if q is not None and (('head' in mode) or mode=='oracle'):loss=loss-lam_q*.5*((rho[j][:,None]*q[j]*(F.log_softmax(A[128:]/.1,-1)+F.log_softmax(B[128:]/.1,-1))).sum(1).mean())
            opt.zero_grad();loss.backward();opt.step()
    return net,hist,(v,kp,nh)
def score(d0,net,tag,sd,ep0=False):
    f=(lambda x:x) if ep0 else (lambda x:feats(net,x));xl,xu,xt=[f(d0[k]) for k in('xl','xu','xt')];K,C=d0['K'],d0['C'];cnt=np.bincount(np.r_[d0['yl'],d0['yu']],minlength=C);out=[]
    g=dict(d0,xl=xl,xu=xu);fe=fit(g,'eb');g['fe']=fe;W=[wiener(x,fe) for x in(xl,xu)];p=cw(g,W,sd);cen=l2(np.stack([W[1][p==j].mean(0) if (p==j).any() else -np.ones(768) for j in range(C)]))
    Wt=wiener(xt,fe);pt=cw(g,[W[0],Wt],sd);cl_=[np.vstack([W[0][d0['yl']==j],W[1][p==j]]) for j in range(C)];cenL=l2(np.stack([v.mean(0) if len(v) else -np.ones(768) for v in cl_]))
    for nme,q in(('CW chuan (gom cum tren Test)',pt),('CW tam D_U + D_L',(Wt@cenL.T).argmax(1))):out.append(dict(data=d0['name'],arm=tag,seed=sd,split='Test',scorer=nme,**met(d0['yt'],q,C,K,cnt)))
    for sp,y,a,b in(('Test',d0['yt'],KMeans(C,n_init=3,random_state=sd).fit_predict(xt),(wiener(xt,fe)@cen.T).argmax(1)),('D_U',d0['yu'],KMeans(C,n_init=3,random_state=sd).fit_predict(xu),p)):
        for cl,q in(('K-means',a),('PLDA+Cap-Ward',b)):out.append(dict(data=d0['name'],arm=tag,seed=sd,split=sp,scorer=cl,**met(y,q,C,K,cnt)))
    def spread(x,y,cs):return np.mean([1-np.linalg.norm(x[y==c].mean(0)) for c in cs if (y==c).sum()>3])
    out[0].update(spread_known=spread(xt,d0['yt'],range(K)),spread_novel=spread(xt,d0['yt'],range(K,C)))
    return out
def audit(d0,net,hid,sd):
    """estimate N->K, size-band label precision from hidden Known classes; compare with the true Novel of D_U (truth used only here)"""
    xl,xu=feats(net,d0['xl']),feats(net,d0['xu']);K0,C=d0['K'],d0['C'];kp=np.setdiff1d(np.arange(K0),hid);mp=np.full(K0,-1);mp[kp]=np.arange(len(kp));h=np.isin(d0['yl'],hid);nh=int(h.sum());nv=d0['yu']>=K0
    g=dict(xl=xl[~h],yl=mp[d0['yl'][~h]],xu=np.vstack([xl[h],xu]),K=len(kp),C=C);s=state(g,sd);k=len(kp);p,z,w=s['p'],s['z'],s['w'];ag=p==z;o=[];macro=lambda e,y:np.mean([e[y==c].mean() for c in np.unique(y)])
    for nme,b in(('Cap-Ward',p<k),('w>0.3',w>.3)):o.append(dict(rule=nme,est=100*b[:nh].mean(),real=100*b[nh:][nv].mean(),est_macro=100*macro(b[:nh],d0['yl'][h]),real_macro=100*macro(b[nh:][nv],d0['yu'][nv])))
    # precision of a label inside its cluster: majority match, for images sent to a Novel cluster or not
    ye=np.r_[d0['yl'][h],d0['yu']];
    yy=ye.copy();m,_=hung(np.where(yy<K0,np.where(np.isin(yy,hid),K0-1-0*yy,0),0)*0+yy,p);ok=m==ye
    for a in(True,False):
        i=(ag[:nh]==a);j=(ag[nh:]==a)&nv;o.append(dict(rule='rho dong y' if a else 'rho bat dong',est=100*ok[:nh][i].mean() if i.any() else np.nan,real=100*ok[nh:][j].mean() if j.any() else np.nan,n=int(i.sum())))
    return o

ARMS=['host','cur','i1_cl_head','i1_cl_head_anch','i1_cl_head_anch_norho','i1_cl_head_hardcw','i1_head_anch','oracle']
def onejob(k,sd,what):
    d=load(FILES[k]);d['name']=k;K=d['K'];rng=np.random.default_rng(100+sd);hid=np.sort(rng.choice(K,max(2,round(.2*K)),replace=False));rs,hs,au=[],[],[];t=time.time()
    if what=='ep0':
        rs+=score(d,None,'ep0',sd,True)
        class I:   # identity net
            cl=staticmethod(lambda x:x)
        au+=[dict(data=k,seed=sd,when='ep0',**x) for x in audit(d,I,hid,sd)]
    elif what.startswith('hide'):
        m='host' if 'host' in what else 'i1_cl_head_anch';ret='return' in what;net,_,_=train(d,m,sd,hidden=hid,ret=20 if ret else None)
        rs+=score(d,net,what,sd)
        if not ret:au+=[dict(data=k,seed=sd,when='giau tu dau, '+m,**x) for x in audit(d,net,hid,sd)]
    else:
        net,h,_=train(d,what,sd,ytrue=d['yu']);rs+=score(d,net,what,sd);hs+=[dict(data=k,seed=sd,arm=what,**x) for x in h]
        if what in('host','i1_cl_head_anch'):au+=[dict(data=k,seed=sd,when='giau sau khi hoc, '+what,**x) for x in audit(d,net,hid,sd)]
    return rs,hs,au,time.time()-t
if __name__=='__main__' and len(sys.argv)>1:
    import os,json;torch.set_num_threads(1);os.makedirs('sur2',exist_ok=True)
    arms=['ep0','host','i1_cl_head_anch','i1_cl_head_anch_noW','i1_cl_head_gate','cur','oracle']
    jobs=[(k,sd,w) for sd in(0,1,2) for k in('Aircraft','Cars-IR10','C100-IR100','IN100-LT') for w in arms if not(sd==2 and k in('C100-IR100','IN100-LT'))]
    for k,sd,w in jobs:
        f=f'sur2/{k}_{sd}_{w}.json'
        try:os.open(f+'.lock',os.O_CREAT|os.O_EXCL)
        except FileExistsError:continue
        try:
            d=load(FILES[k]);d['name']=k;t=time.time()
            if w=='ep0':res,h=score(d,None,w,sd,True),[]
            else:
                net,h,_=train(d,w,sd,ytrue=d['yu']);res=score(d,net,w,sd);h=[dict(data=k,seed=sd,arm=w,**x) for x in h];torch.save(net.state_dict(),f[:-5]+'.pt')
            json.dump([res,h,[],time.time()-t],open(f,'w'),default=float);print(k,sd,w,round(time.time()-t),flush=True)
        except Exception:import traceback;traceback.print_exc()
