"""Read the stand-in grid sur/*.json, write paired summaries. usage: exec or python sur_read.py"""
import json,glob,pandas as pd,numpy as np
pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
SRC=globals().get('SRC','sur')
R,H,A=[],[],[]
for f in sorted(glob.glob(SRC+'/*.json')):
    r,h,a,t=json.load(open(f));R+=r;H+=h;A+=a
R,H,A=map(pd.DataFrame,(R,H,A))
M=['All','Old','New','kFew','uFew','NK','NN','NKsh','NNsh']
def paired(base='host',base_scorer=None):
    """arm minus base, same data, seed, split; base_scorer lets the base use another scorer (fairness check)"""
    b=R[R.arm==base]
    if base_scorer:b=b[b.scorer==base_scorer].drop(columns='scorer')
    k=['data','seed','split']+([] if base_scorer else ['scorer'])
    m=R[R.arm!=base].merge(b[k+M],on=k,suffixes=('','_b'))
    for c in M:m['d'+c]=m[c]-m[c+'_b']
    return m
def summ(m,keys=('data','split','scorer','arm'),cols=('dAll','dNew','dNK')):
    g=m.groupby(list(keys));o=g.agg(n=('seed','nunique'),**{c:(c,'mean') for c in cols},**{c+'_min':(c,'min') for c in cols},**{c+'_max':(c,'max') for c in cols}).round(1);return o
