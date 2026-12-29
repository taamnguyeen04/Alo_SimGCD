"""Kiem tra tham do, dac trung ep0, CPU: diem "chenh Known-Novel" so voi w(x), va lop Novel doi tam. Nhan that chi dung de cham.
python 03_margin_check.py --gcd-root D:/gcd-hosts --src ..   -> margin_check.csv"""
import sys,subprocess
if not sys.flags.utf8_mode: sys.exit(subprocess.call([sys.executable,'-X','utf8',*sys.argv]))
import os,argparse,warnings;warnings.filterwarnings('ignore')
ap=argparse.ArgumentParser();ap.add_argument('--gcd-root',default='D:/gcd-hosts');ap.add_argument('--src',default='..');a=ap.parse_args()
here=os.path.dirname(os.path.abspath(__file__));s=open(os.path.join(here,'02_part_w_test.py'),encoding='utf-8').read()
s='import argparse, json, os, subprocess, sys, time, warnings\n'+s[s.index('ap = argparse'):s.index('def stepA')]
sys.argv=['x','A','--gcd-root',a.gcd_root,'--src',a.src];exec(s)
from sklearn.metrics import roc_auc_score
rows=[]
for k in ('Aircraft','Cars-IR10','C100-IR100','IN100-LT'):
  d=G['load'](G['FILES'][k]);d['name']=k;K,C,yl,yu=d['K'],d['C'],d['yl'],d['yu'];kn=yu<K;nl=np.bincount(yl,minlength=K);few=kn&(nl[np.minimum(yu,K-1)]<=np.quantile(nl,.33))
  for sd in range(3):
    st=G['state'](d,sd);p,L=st['p'],st['L'];Lg,og,n=evidence(d,d['xl'],d['xu'],sd);w=G['pval'](Lg,og,yl,n).max(1)
    m=L[:,:K].max(1)-L[:,K:].max(1)                                   # tam Novel = cum Cap-Ward, bo chinh anh dang xet
    T=np.zeros((C,C));np.add.at(T,(p,yu),1);maj=T.argmax(1);has=np.zeros(C,bool);has[[maj[j] for j in range(K,C) if T[j].sum()>0]]=True   # lop co it nhat mot cum Novel ma no chiem da so
    f=d['fp'];lam=np.maximum(f['g'][:r]-1,1e-3);co=G['coords'];S,nn,_=G['stat'](co(d['xl'],f,r),yl,K);U=co(d['xu'],f,r);R=np.zeros((len(yu),C));R[np.arange(len(yu)),yu]=1;R[:,:K]=0
    Lo=G['LL'](U,np.vstack([S,np.zeros((C-K,r))])+R.T@U,np.r_[nn,np.zeros(C-K)]+R.sum(0),lam,True,W=R);mo=Lo[:,:K].max(1)-Lo[:,K:].max(1)
    st_img=~kn&~has[yu]
    for nm,v in (('w Global',w),('chenh Known-Novel',m),('tran: tam Novel that',mo)):
        t=np.quantile(v[kn],.1);c=v<t
        rows.append(dict(data=k,seed=sd,diem=nm,AUROC=100*roc_auc_score(kn,v),Novel_bat=100*c[~kn].mean(),kFew_nham=100*c[few].mean(),bat_lop_co_tam=100*c[~kn&has[yu]].mean(),bat_lop_doi_tam=100*c[st_img].mean() if st_img.any() else np.nan,lop_doi_tam=100*(~has[K:]).mean(),anh_doi_tam=100*st_img.sum()/(~kn).sum(),NK_CapWard_co_tam=100*(p[~kn&has[yu]]<K).mean(),NK_CapWard_doi_tam=100*(p[st_img]<K).mean() if st_img.any() else np.nan))
  print(k,'xong',flush=True)
R=pd.DataFrame(rows);R.to_csv('margin_check.csv',index=False);print(R.groupby(['data','diem'],sort=False).mean(numeric_only=True).drop(columns='seed').round(1).to_string());print(R.pivot_table(index=['data','diem'],columns='seed',values='Novel_bat',sort=False).round(1).to_string())
