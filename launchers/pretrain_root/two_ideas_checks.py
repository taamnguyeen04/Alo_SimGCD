#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-22 08:50 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_zsrrxcxqd1916ahbr80xmcfjd2 · succeeded ─────────────────────────────────────────────

import numpy as np,pandas as pd,time,os
if 'DATA' not in globals():
    S=open('stage0_ep0_real_features.py').read();exec(S[:S.index('rows=[];t=time.time()')])
    for d in DATA.values(): d['fe']=fit(d,'eb');d['fp']=fit(d,'pooled')
# ORACLE-LABEL DIAGNOSTIC (never a method): given n true images of each Novel class, how good is its centre?
def centre_test(k,r=64,ns=(1,3,5,10),reps=5):
    d=DATA[k];K,C=d['K'],d['C'];ff=d['fp'];lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu,pt=[coords(d[q],ff,r) for q in('xl','xu','xt')];yu,yt=d['yu'],d['yt'];same=k=='Herbarium-19'
    Sk,nk,_=stat(pl,d['yl'],K);MK=(lam/(nk[:,None]*lam+1))*Sk; out=[]
    for rep in range(reps if not same else 2):
        rng=np.random.default_rng(rep)
        for n in ns:
            idx={c:rng.permutation(np.where(yu==c)[0]) for c in range(K,C)};use=[c for c in idx if len(idx[c])>=(n+3 if same else n)]
            if len(use)<10: continue
            X=np.stack([pu[idx[c][:n]].mean(0) for c in use])
            if same: hold=np.concatenate([idx[c][n:] for c in use]);E,ye=pu[hold],yu[hold]
            else: q=np.isin(yt,use);E,ye=pt[q],yt[q]
            a=n*lam/(1+n*lam)                                  # IMDb form: v/(v+m), m_d = 1/lambda_d
            meth={'raw mean':(X,None),'IMDb, one m':((n/(n+1/np.median(lam)))*X,None),'IMDb, m_d=1/lam_d':(a*X,None)}
            D2=((X[:,None]*a-MK[None])**2/(1+0)).sum(-1);nn=np.argsort(D2,1)[:,:5]
            # between-class spread around the mean of the 5 nearest Known, estimated from Known classes only (leave-one-class-out)
            dk=((MK[:,None]-MK[None])**2).sum(-1);np.fill_diagonal(dk,np.inf);nk5=np.argsort(dk,1)[:,:5];P=MK[nk5].mean(1)
            b=np.clip((MK*P).sum(0)/np.maximum((P*P).sum(0),1e-9),0,1);res=np.maximum(((MK-b*P)**2).mean(0)-np.mean(1/np.maximum(nk,1)),1e-3)
            pr=b*MK[nn].mean(1);a2=n*res/(1+n*res);meth['IMDb, prior = 5 nearest Known']=(a2*X+(1-a2)*pr,None)
            rp=MK[rng.integers(0,K,(len(use),5))].mean(1);meth['control: 5 random Known']=(a2*X+(1-a2)*b*rp,None)
            use=np.array(use);tm=np.stack([E[ye==c].mean(0) if (ye==c).any() else np.full(r,np.nan) for c in use])
            for m,(Mh,_) in meth.items():
                dn=((E[:,None]-Mh[None])**2).sum(-1) if len(E)*len(use)*r<2e8 else (E**2).sum(1)[:,None]-2*E@Mh.T+(Mh**2).sum(1)
                acc=np.mean([ (use[dn[ye==c].argmin(1)]==c).mean() for c in use if (ye==c).any()])
                dK=(E**2).sum(1)[:,None]-2*E@MK.T+(MK**2).sum(1);swallow=(dK.min(1)<dn.min(1)).mean()
                out.append(dict(data=k,rep=rep,n=n,method=m,acc=100*acc,to_known=100*swallow,err=np.nanmean(((Mh-tm)**2).sum(1)),classes=len(use)))
    return out
t=time.time();Z=pd.DataFrame(sum([centre_test(k) for k in DATA],[]));Z.to_csv('idea_imdb_centres.csv',index=False);print(round(time.time()-t),'s')
for c in('acc','to_known','err'):print(c);print(Z.pivot_table(index=['n','method'],columns='data',values=c,sort=False).round(1).to_string())
print(Z.groupby(['data','n']).classes.first().unstack())

# ── cell 2 · run_whkp55p82kd1veq811x86kdda4 · succeeded ─────────────────────────────────────────────

import warnings;warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
S=open('stage0_ep0_real_features.py').read()
exec(S[S.index("R0='/mnt"):S.index("d=DATA['Herbarium-19'];print")]);exec(S[S.index('def loo_own'):S.index('# ---------- calibration')]);exec(S[S.index('def cv_own'):S.index('cal=[];',S.index('def cv_own'))]);exec(S[S.index('def met('):S.index('# ── cell 3')])
r=64;t=time.time()
def cw(d,W,sd):
    K,C=d['K'],d['C'];u=W[1];fine=KMeans(min(len(u),2*C),n_init=2 if K<300 else 1,random_state=sd).fit_predict(u);w=ebw(u,C,xl=W[0],yl=d['yl'],fine_labels=fine,mode='cap_ward');Gp=np.unique(w['pred']);anc=np.unique(w['pred'][w['in_anchor']])
    M=l2(stat(W[0],d['yl'],K)[0]);cen=l2(np.stack([u[w['pred']==g].mean(0) for g in Gp]));a,b=linear_sum_assignment(-(cen[anc]@M.T));mp={anc[i]:j for i,j in zip(a,b)};nx=K
    for g in Gp:
        if g not in mp: mp[g]=nx;nx+=1
    return np.array([mp[g] for g in w['pred']])
def job2(a):
    k,sd=a;d=DATA[k];K,C,yl,yu=d['K'],d['C'],d['yl'],d['yu'];nv=yu>=K;cnt=np.bincount(np.r_[yl,yu],minlength=C);ff=d['fp'];lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu,pt=[coords(d[q],ff,r) for q in('xl','xu','xt')];SL,nL,_=stat(pl,yl,K);g1,g2,g3=[],[],[]
    W=[wiener(d[q],d['fe']) for q in('xl','xu')]
    Lk=LL(pu,SL,nL,lam,True);own=cv_own(d,True,(r,),seed=sd)[(r,True)];s=pval(Lk,own,yl,nL).max(1);raw=d['xu']@l2(stat(d['xl'],yl,K)[0]).T;pc=np.exp((raw-raw.max(1,keepdims=True))/.1);conf=1/pc.sum(1);cp=W[1]@l2(stat(W[0],yl,K)[0]).T
    if sd==0:
        for nme,sc,pr in(('do tin softmax cosine (kieu D1)',conf,raw.argmax(1)),('PLDA cosine',cp.max(1),cp.argmax(1)),('w(x) cross-fit',s+1e-6*Lk.max(1),Lk.argmax(1))):
            o=np.argsort(-sc)
            for fr in(.1,.2): q=o[:int(fr*len(o))];g1.append(dict(data=k,gate=nme,frac=fr,novel_pct=100*nv[q].mean(),label_acc=100*(pr[q]==yu[q]).mean(),kFew_cov=100*np.isin(q,np.where(~nv&(nL[np.minimum(yu,K-1)]<=np.quantile(nL,.33)))[0]).mean()))
    p=cw(d,W,sd);R=np.zeros((len(pu),C));R[np.arange(len(pu)),p]=1;Rn=R.copy();Rn[:,:K]=0          # Known centres: labelled only. Novel centres: Cap-Ward members
    n=np.r_[nL,np.zeros(C-K)]+Rn.sum(0);Sx=np.vstack([SL,np.zeros((C-K,r))])+Rn.T@pu;empty=n<1
    m,_h=hung(yu,p);tail=nv&(cnt[yu]<=np.quantile(cnt[K:],.33))
    for nme,shr in(('tam trung binh',False),('tam IMDb',True)):
        c=n[:,None];mu=(Sx/np.maximum(c,1))*((c*lam/(1+c*lam)) if shr else 1)
        D=(pu**2).sum(1)[:,None]-2*pu@mu.T+(mu**2).sum(1);D[:,empty]=np.inf
        i=np.where(p>=K)[0];c1=n[p[i]][:,None]-1;sx=Sx[p[i]]-pu[i];ml=(sx/np.maximum(c1,1))*((c1*lam/(1+c1*lam)) if shr else 1);D[i,p[i]]=np.where(c1[:,0]>0,((pu[i]-ml)**2).sum(1),np.inf)   # leave-one-out
        z=D.argmin(1);ag=z==p;ok=m==yu
        gz=p.copy();g2.append(dict(data=k,seed=sd,centre=nme,agree=100*ag.mean(),acc_agree=100*ok[ag].mean(),acc_disagree=100*ok[~ag].mean(),tail_share_all=100*tail.mean(),tail_agree=100*ag[tail].mean(),known_agree=100*ag[~nv].mean(),proto_All=met(yu,z,C,K,cnt)['All'],cw_All=met(yu,p,C,K,cnt)['All'],proto_NK=met(yu,z,C,K,cnt)['NK'],cw_NK=met(yu,p,C,K,cnt)['NK']))
        if shr:                                                       # images vote for their cluster; IMDb weighted rating
            cs=[c for c in range(K,C) if (p==c).any()];v=np.array([(p==c).sum() for c in cs]);Rr=np.array([ag[p==c].mean() for c in cs]);Cm=(v*Rr).sum()/v.sum();mm=np.median(v);WR=v/(v+mm)*Rr+mm/(v+mm)*Cm
            pur=np.array([np.bincount(yu[p==c]).max()/(p==c).sum() for c in cs]);isn=np.array([np.bincount(yu[p==c]).argmax()>=K for c in cs])
            for nn,q in(('R (ty le phieu)',Rr),('IMDb WR',WR),('chi kich thuoc v',v)):
                o=np.argsort(-q,kind='stable')[:len(q)//2];g3.append(dict(data=k,seed=sd,rank=nn,rho=spearmanr(q,pur)[0],purity_top=100*pur[o].mean(),purity_all=100*pur.mean(),novel_top=100*isn[o].mean(),classes_top=len({np.bincount(yu[p==cs[j]]).argmax() for j in o})))
    return g1,g2,g3
with threadpool_limits(1),ThreadPoolExecutor(4) as ex: rs=list(ex.map(job2,[('Herbarium-19',0)]+[(k,s) for k in DATA if k!='Herbarium-19' for s in range(3)]))
G1,G2,G3=[pd.DataFrame(sum([x[j] for x in rs],[])) for j in range(3)]
for n_,g in(('gate',G1),('agree',G2),('cluster_rank',G3)):g.to_csv(f'idea_{n_}.csv',index=False)
pd.set_option('display.width',250);print(round(time.time()-t),'s')
print(G1.pivot_table(index=['frac','gate'],columns='data',values='novel_pct',sort=False).round(1).to_string());print('label acc');print(G1.pivot_table(index=['frac','gate'],columns='data',values='label_acc',sort=False).round(1).to_string());print('kFew cov');print(G1.pivot_table(index=['frac','gate'],columns='data',values='kFew_cov',sort=False).round(1).to_string())
print(G2.groupby(['data','centre']).mean(numeric_only=True).drop(columns='seed').round(1).to_string());print(G3.groupby(['data','rank']).mean(numeric_only=True).drop(columns='seed').round(2).to_string())
# does shrinking Novel centres steal Known images? all Novel classes get n oracle images; Known centres from D_L
q=[]
for k in DATA:
    if k=='Herbarium-19':continue
    d=DATA[k];K,C=d['K'],d['C'];ff=d['fp'];lam=np.maximum(ff['g'][:r]-1,1e-3);pl,pu,pt=[coords(d[z],ff,r) for z in('xl','xu','xt')];Sk,nk,_=stat(pl,d['yl'],K);nk=nk[:,None];yt=d['yt']
    for n in(1,3,5):
        rng=np.random.default_rng(0);use=[c for c in range(K,C) if (d['yu']==c).sum()>=n];X=np.stack([pu[rng.permutation(np.where(d['yu']==c)[0])[:n]].mean(0) for c in use])
        for nme,Mk,Mn in(('raw',Sk/nk,X),('IMDb ca hai phia',Sk/nk*(nk*lam/(1+nk*lam)),X*(n*lam/(1+n*lam)))):
            dk=((pt**2).sum(1)[:,None]-2*pt@Mk.T+(Mk**2).sum(1)).min(1);dn=((pt**2).sum(1)[:,None]-2*pt@Mn.T+(Mn**2).sum(1)).min(1);q.append(dict(data=k,n=n,centre=nme,N_to_K=100*(dk<dn)[yt>=K].mean(),K_to_N=100*(dn<dk)[yt<K].mean()))
Q=pd.DataFrame(q);Q.to_csv('idea_imdb_both_errors.csv',index=False);print(Q.pivot_table(index=['n','centre'],columns='data',values=['N_to_K','K_to_N'],sort=False).round(1).to_string())

# ── cell 3 · run_qxbgex0ehzeyjmvwmv7gamfgcy · succeeded ─────────────────────────────────────────────

t=time.time()
def onepass(pl,yl,pu,p,K,C,lam):          # Known centres from labels only, Novel centres from Cap-Ward clusters, leave-one-out, nearest centre
    SL,nL,_=stat(pl,yl,K);R=np.zeros((len(pu),C));R[np.arange(len(pu)),p]=1;R[:,:K]=0;n=np.r_[nL,np.zeros(C-K)]+R.sum(0);Sx=np.vstack([SL,np.zeros((C-K,pl.shape[1]))])+R.T@pu;mu=Sx/np.maximum(n,1)[:,None]
    D=(pu**2).sum(1)[:,None]-2*pu@mu.T+(mu**2).sum(1);D[:,n<1]=np.inf;i=np.where(p>=K)[0];c1=n[p[i]][:,None]-1;ml=(Sx[p[i]]-pu[i])/np.maximum(c1,1);D[i,p[i]]=np.where(c1[:,0]>0,((pu[i]-ml)**2).sum(1),np.inf);return D.argmin(1)
def gate_s(d,ff,xq,seed):
    lam=np.maximum(ff['g'][:r]-1,1e-3);S_,n_,_=stat(coords(d['xl'],ff,r),d['yl'],d['K']);return pval(LL(coords(xq,ff,r),S_,n_,lam,True),cv_own(d,True,(r,),seed=seed)[(r,True)],d['yl'],n_).max(1)
def job3(a):
    k,sd=a;d=DATA[k];K,C,yl,yu=d['K'],d['C'],d['yl'],d['yu'];nv=yu>=K;lamf=lambda ff:np.maximum(ff['g'][:r]-1,1e-3);o=[]
    W=[wiener(d[q],d['fe']) for q in('xl','xu')];p=cw(d,W,sd);ff=d['fp'];z=onepass(coords(d['xl'],ff,r),yl,coords(d['xu'],ff,r),p,K,C,lamf(ff));s=gate_s(d,ff,d['xu'],sd)
    real={'cw':(p<K)[nv].mean(),'proto':(z<K)[nv].mean(),**{f'w>{x}':(s>x)[nv].mean() for x in(.1,.3,.5)}}
    cnt=np.bincount(np.r_[yl,yu],minlength=C);perf=[dict(data=k,seed=sd,method=m,**met(yu,q,C,K,cnt)) for m,q in(('Cap-Ward',p),('kiem mot luot',z))]
    rng=np.random.default_rng(100+sd);hid=np.sort(rng.choice(K,max(2,int(round(.3*K))),replace=False));kp=np.setdiff1d(np.arange(K),hid);mp=np.full(K,-1);mp[kp]=np.arange(len(kp));h=np.isin(yl,hid);nh=int(h.sum())
    q=dict(xl=d['xl'][~h],yl=mp[yl[~h]],K=len(kp),C=C,xu=np.vstack([d['xl'][h],d['xu']]),yu=None);q['fe']=fit(q,'eb');q['fp']=fit(q,'pooled');W2=[wiener(q[j],q['fe']) for j in('xl','xu')];p2=cw(q,W2,sd);f2=q['fp'];z2=onepass(coords(q['xl'],f2,r),q['yl'],coords(q['xu'],f2,r),p2,q['K'],C,lamf(f2));s2=gate_s(q,f2,d['xl'][h],sd)
    est={'cw':(p2[:nh]<q['K']).mean(),'proto':(z2[:nh]<q['K']).mean(),**{f'w>{x}':(s2>x).mean() for x in(.1,.3,.5)}}
    return [dict(data=k,seed=sd,rule=m,estimated=100*est[m],real=100*real[m],hidden_classes=len(hid),hidden_images=nh) for m in real],perf
with threadpool_limits(1),ThreadPoolExecutor(4) as ex: rs=list(ex.map(job3,[('Herbarium-19',0)]+[(k,s) for k in DATA if k!='Herbarium-19' for s in range(3)]))
H=pd.DataFrame(sum([x[0] for x in rs],[]));V=pd.DataFrame(sum([x[1] for x in rs],[]));H.to_csv('idea_hidden_known_audit.csv',index=False);V.to_csv('idea_onepass_check.csv',index=False);print(round(time.time()-t),'s')
print(H.groupby(['data','rule'],sort=False)[['estimated','real']].mean().unstack(1).round(1).to_string());print(H.groupby('data')[['hidden_classes','hidden_images']].mean())
g=H.groupby(['data','rule'])[['estimated','real']].mean();g['gap']=g.estimated-g.real;print(g.gap.unstack().round(1).to_string())
print(V.groupby(['data','method'],sort=False)[['All','Old','New','kFew','uFew','NK','NN','NKsh','NNsh']].mean().round(1).to_string())

