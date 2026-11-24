"""Extended DNM validation. Run from command line; see README."""
from pathlib import Path
import argparse, itertools, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import pearsonr
from plot_figure7 import figure
from mutation_field_utils import (BASES, COMP, rc_flank, load_av_transitions,
    load_carlson_transitions, reference_predictors, build_reference_cycles,
    build_dnm_cycles, rc_block_bootstrap_correlation, _conditional_loglik_gradient)

LABELS = ['AV','ERV','MAC10plus']
KEY = ['context','source','target']
DISPLAY = ['Aggarwala–\nVoight','Extremely\nrare','MAC ≥ 10']
SEED = 20261124
GREEN, PINK, BLUE = '#789282','#BC9298','#8798B7'

def block(c): return min(c,rc_flank(c))
def features(label): return [f'{p}_{label}' for p in ['symmetric','gradient','curl']]

def load_counts(root):
    candidates=[root/'jonsson_DNM_directed_7mer_counts.csv',root/'jonsson_dnm_cycle_outputs'/'jonsson_DNM_directed_7mer_counts.csv']
    p=next((p for p in candidates if p.exists()),None)
    if p is None: raise FileNotFoundError('Run prepare_dnm_counts.py first (see README).')
    df=pd.read_csv(p)
    if not set(KEY+['count']).issubset(df): raise ValueError('Unexpected counts columns')
    if df.duplicated(KEY).any() or len(df)!=49152: raise ValueError('Expected all 49,152 unique directed edges, including zeros')
    if not df.context.str.fullmatch('[ACGT]{6}').all() or not df.source.isin(BASES).all() or not df.target.isin(BASES).all() or (df.source==df.target).any(): raise ValueError('Invalid contexts or edges')
    if not np.isfinite(df['count']).all() or (df['count']<0).any() or (df['count']%1!=0).any(): raise ValueError('Invalid counts')
    if df['count'].sum()!=98579: raise ValueError('DNM checkpoint failed: expected 98,579 events')
    return df[KEY+['count']]

def load_references(root):
    tables,cycles={},{}
    raw_av=root/'ng-Copy1.3511-tab8.csv'; raw_ca=root/'41467_2018_5936_MOESM3_ESM.xlsx'
    for label in LABELS:
        raw=raw_av if label=='AV' else raw_ca
        exported=next((p for p in [root/f'reference_predictors_{label}.csv',root/'jonsson_dnm_cycle_outputs'/f'reference_predictors_{label}.csv'] if p.exists()),None)
        if exported is not None:
            tables[label]=pd.read_csv(exported)
        if raw.exists():
            t=load_av_transitions(raw) if label=='AV' else load_carlson_transitions(raw, 'ERV_rel_rate' if label=='ERV' else 'MAC10_rel_rate')
            raw_table=reference_predictors(t,label)
            cycles[label]=build_reference_cycles(t,label)
            if exported is not None:
                a=tables[label].sort_values(KEY).reset_index(drop=True); b=raw_table.sort_values(KEY).reset_index(drop=True)
                if not a[KEY].equals(b[KEY]) or not np.allclose(a[features(label)],b[features(label)],rtol=1e-9,atol=1e-10): raise ValueError(f'Raw/exported predictors disagree: {label}')
            else: tables[label]=raw_table
        if label not in tables: raise FileNotFoundError(f'Missing raw or exported predictors for {label}')
        if tables[label].duplicated(KEY).any(): raise ValueError(f'Duplicate predictors {label}')
        if label not in cycles:
            # Complete K4 predictor tables cannot reconstruct cycles on incomplete K4s.
            # Prefer original raw rates for exact reproduction of panels a/b.
            f=tables[label]; lookup={(c,a,b):g+h for c,a,b,g,h in f[KEY+[f'gradient_{label}',f'curl_{label}']].itertuples(index=False,name=None)}
            rows=[]
            for c in sorted(f.context.unique()):
                for a,b,d in itertools.combinations(BASES,3):
                    rows.append((c,a+b+d,sum(lookup.get((c,x,y),np.nan) for x,y in [(a,b),(b,d),(d,a)])))
            cycles[label]=pd.DataFrame(rows,columns=['context','triplet',f'affinity_{label}'])
            print(f'WARNING {label}: cycle support restricted to exported complete-K4 predictors; use raw rates for exact Figure 7 reproduction.')
    return tables,cycles

def prepare(counts,tables,common=True):
    frames={}
    for label in LABELS:
        f=counts.merge(tables[label][KEY+features(label)],on=KEY,validate='one_to_one')
        f=f[np.isfinite(f[features(label)]).all(axis=1)].copy()
        f['group']=f.context+'|'+f.source
        g=f.groupby('group')['count']; f=f[(g.transform('size')==3)&(g.transform('sum')>0)].copy()
        frames[label]=f
    if common:
        groups=set.intersection(*(set(f.group) for f in frames.values()))
        frames={l:f[f.group.isin(groups)].copy() for l,f in frames.items()}
    return frames

def arrays(f,label):
    f=f.sort_values(['group','target']).reset_index(drop=True)
    group=f.iloc[::3]
    y=f['count'].to_numpy(float).reshape(-1,3)
    raw=f[features(label)].to_numpy(float).reshape(-1,3,3)
    cls=np.column_stack([((f.source==a)&(f.target==b)).to_numpy(float) for a in BASES for b in sorted(set(BASES)-{a})[1:]]).reshape(-1,3,8)
    blocks=np.array([block(c) for c in group.context]); non=(group.context.str[2]!='C')&(group.context.str[3]!='G')
    return y,raw,cls,blocks,non.to_numpy(),group.group.to_numpy()

def standardize(raw,cls,train):
    mean=raw[train].mean(axis=(0,1)); sd=raw[train].std(axis=(0,1))
    if (sd<=0).any(): raise ValueError('Constant predictor in training')
    return np.concatenate([cls,(raw-mean)/sd],axis=2),mean,sd

def fit(x,y):
    r=minimize(_conditional_loglik_gradient,np.zeros(x.shape[-1]),args=(x,y),jac=True,method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-12,'gtol':1e-7,'maxls':50})
    if not r.success: raise RuntimeError(f'Optimization failed: {r.message}')
    eta=x@r.x; p=np.exp(eta-logsumexp(eta,axis=1)[:,None]); n=y.sum(1)
    centered=x-(p[:,:,None]*x).sum(1)[:,None,:]
    H=np.einsum('g,gk,gki,gkj->ij',n,p,centered,centered)
    if np.linalg.matrix_rank(H)<len(r.x): raise RuntimeError('Rank-deficient model Hessian')
    return r.x,np.sqrt(np.diag(np.linalg.inv(H)))

def ll_group(x,y,b):
    eta=x@b
    return (y*(eta-logsumexp(eta,axis=1)[:,None])).sum(1)

def block_interval(gain,counts,blocks,nboot,seed):
    f=pd.DataFrame({'gain':gain,'n':counts,'block':blocks}).groupby('block')[['gain','n']].sum().to_numpy()
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(nboot):
        v=f[rng.integers(len(f),size=len(f))].sum(0); vals.append(v[0]/v[1])
    return np.quantile(vals,[.025,.975])

def models(counts,tables,out,nboot):
    # Native support for original checkpoint; common support for new comparisons.
    native=prepare(counts,tables,False); common=prepare(counts,tables,True)
    rows=[]; folds=[]; predictions=[]; scales=[]; summaries=[]
    base=arrays(common['AV'],'AV'); blocks=base[3]; groups=base[5]
    # Assign folds once, before stratification; reused across references and strata.
    unique=np.unique(blocks); rng=np.random.default_rng(SEED); rng.shuffle(unique)
    fold_map={b:i%5 for i,b in enumerate(unique)}
    pd.DataFrame({'rc_block':list(fold_map),'fold':list(fold_map.values())}).to_csv(out/'fold_assignment.csv',index=False)
    for label in LABELS:
        for support,frame in [('native',native[label]),('common',common[label])]:
            y,raw,cls,bl,non,ids=arrays(frame,label)
            if support=='common' and not np.array_equal(ids,groups): raise RuntimeError('Common support order mismatch')
            for subset,mask in [('all',np.ones(len(y),bool)),('non_CpG_flanks',non)]:
                if support=='native' and subset!='all': continue
                yy,rr,cc,bb,ii=y[mask],raw[mask],cls[mask],bl[mask],ids[mask]
                x,mu,sd=standardize(rr,cc,np.arange(len(yy)))
                beta,se=fit(x,yy); red,_=fit(x[:,:,:-1],yy)
                ll=ll_group(x,yy,beta).sum(); lr=ll_group(x[:,:,:-1],yy,red).sum()
                # Cluster sandwich: independent RC flank blocks, conditional on fixed predictors.
                eta=x@beta; p=np.exp(eta-logsumexp(eta,axis=1)[:,None]); n=yy.sum(1)
                z=x-(p[:,:,None]*x).sum(1)[:,None,:]
                H=np.einsum('g,gk,gki,gkj->ij',n,p,z,z); inv=np.linalg.inv(H)
                score=np.einsum('gki,gk->gi',x,yy-n[:,None]*p)
                _,codes=np.unique(bb,return_inverse=True); ss=np.zeros((codes.max()+1,x.shape[-1])); np.add.at(ss,codes,score)
                G=len(ss); robust=np.sqrt(max(0,(inv@(ss.T@ss*G/(G-1))@inv)[-1,-1]))
                rows.append(dict(reference=label,support=support,subset=subset,n_groups=len(yy),n_events=int(yy.sum()),n_blocks=G,beta_curl=beta[-1],se_model=se[-1],se_cluster=robust,ci_low=beta[-1]-1.96*robust,ci_high=beta[-1]+1.96*robust,loglik_full=ll,loglik_reduced=lr,gain_per_event=(ll-lr)/yy.sum(),lrt=2*(ll-lr),curl_sd=sd[-1],beta_curl_unscaled=beta[-1]/sd[-1]))
                if support!='common': continue
                fid=np.array([fold_map[b] for b in bb]); gains=np.full(len(yy),np.nan)
                for k in range(5):
                    train=np.flatnonzero(fid!=k); test=np.flatnonzero(fid==k)
                    if not len(test) or set(bb[train])&set(bb[test]): raise RuntimeError('Invalid group split')
                    xx,mu,sd=standardize(rr,cc,train)
                    bf,_=fit(xx[train],yy[train]); br,_=fit(xx[train,:,:-1],yy[train])
                    lf=ll_group(xx[test],yy[test],bf); lred=ll_group(xx[test,:,:-1],yy[test],br); gains[test]=lf-lred
                    folds.append(dict(reference=label,subset=subset,fold=k,n_train_groups=len(train),n_test_groups=len(test),n_test_events=int(yy[test].sum()),ll_full=lf.sum(),ll_reduced=lred.sum(),gain_per_event=gains[test].sum()/yy[test].sum(),beta_curl=bf[-1]))
                    for j,pname in enumerate(['symmetric','gradient','curl']): scales.append(dict(reference=label,subset=subset,fold=k,predictor=pname,train_mean=mu[j],train_sd=sd[j]))
                if not np.isfinite(gains).all(): raise RuntimeError('Missing OOF predictions')
                nn=yy.sum(1); low,high=block_interval(gains,nn,bb,nboot,SEED)
                summaries.append(dict(reference=label,subset=subset,n_events=int(nn.sum()),n_groups=len(yy),gain_per_event=gains.sum()/nn.sum(),ci_low=low,ci_high=high))
                predictions.extend(dict(reference=label,subset=subset,group=g,rc_block=b,fold=int(k),n_events=int(n),ll_gain=v) for g,b,k,n,v in zip(ii,bb,fid,nn,gains))
    results=pd.DataFrame(rows); cv=pd.DataFrame(summaries)
    for name,df in [('multinomial_fits',results),('cv_summary',cv),('cv_folds',pd.DataFrame(folds)),('cv_group_scores',pd.DataFrame(predictions)),('cv_training_scales',pd.DataFrame(scales))]: df.to_csv(out/f'{name}.csv',index=False)
    return results,cv

def cycle_results(counts,cycles,out,nboot):
    rows=[]; dnm=build_dnm_cycles(counts); dnm=dnm[dnm.complete_six_directions].copy()
    if len(dnm)!=1823: raise ValueError('Expected 1,823 complete DNM cycles')
    dnm_rows=[]; scatter=None
    for l in LABELS:
        d=dnm.merge(cycles[l],on=['context','triplet']).dropna(subset=[f'affinity_{l}'])
        for name,f in [('all',d),('non_CpG',d[~d.cpg_state]),('CpG',d[d.cpg_state])]:
            dnm_rows.append(dict(reference=l,stratum=name,**rc_block_bootstrap_correlation(f,f'affinity_{l}','affinity_DNM',n_boot=nboot)))
        if l=='ERV': scatter=d
        if l=='AV': continue
        x=cycles['AV'].merge(cycles[l],on=['context','triplet'])
        x['orbit']=[min((c,t),(rc_flank(c),''.join(sorted(COMP[a] for a in t)))) for c,t in zip(x.context,x.triplet)]
        x=x.sort_values(['context','triplet']).drop_duplicates('orbit').dropna(subset=['affinity_AV',f'affinity_{l}']).copy()
        x['cpg_state']=[any((c[2]+a=='CG' or a+c[3]=='CG') for a in t) for c,t in zip(x.context,x.triplet)]
        for name,f in [('all',x),('non_CpG',x[~x.cpg_state]),('CpG',x[x.cpg_state])]:
            rows.append(dict(reference=l,stratum=name,**rc_block_bootstrap_correlation(f,'affinity_AV',f'affinity_{l}',n_boot=nboot)))
        cols=['affinity_AV',f'affinity_{l}']; z=x[cols]-x.groupby(['triplet','cpg_state'])[cols].transform('mean')
        rows.append(dict(reference=l,stratum='residual',n=len(z),pearson_r=pearsonr(z.iloc[:,0],z.iloc[:,1]).statistic,ci95_low=np.nan,ci95_high=np.nan))
    a=pd.DataFrame(rows); b=pd.DataFrame(dnm_rows)
    a.to_csv(out/'carlson_cycle_summary.csv',index=False); b.to_csv(out/'dnm_cycle_summary.csv',index=False); scatter.to_csv(out/'figure7b_points.csv',index=False)
    return a,b,scatter

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path('../data')); p.add_argument('--output-dir',type=Path,default=Path('results')); p.add_argument('--bootstrap',type=int,default=1000); args=p.parse_args()
    if args.bootstrap<20: raise ValueError('Use at least 20 bootstrap replicates')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    counts=load_counts(args.data_dir); tables,cycles=load_references(args.data_dir)
    fits,cv=models(counts,tables,args.output_dir,args.bootstrap)
    a,b,points=cycle_results(counts,cycles,args.output_dir,args.bootstrap)
    expected={'AV':(98579,.245670,3719.672860),'ERV':(98579,.256494,4177.980531),'MAC10plus':(98575,.251153,3633.808565)}
    audit=[]
    for l,(n,beta,lrt) in expected.items():
        r=fits[(fits.reference==l)&(fits.support=='native')].iloc[0]
        ok=int(r.n_events)==n and abs(r.beta_curl-beta)<1e-4 and abs(r.lrt-lrt)<.1
        audit.append(dict(reference=l,expected_events=n,observed_events=r.n_events,expected_beta=beta,observed_beta=r.beta_curl,expected_LRT=lrt,observed_LRT=r.lrt,passed=ok))
    pd.DataFrame(audit).to_csv(args.output_dir/'replication_check.csv',index=False)
    if not all(r['passed'] for r in audit): raise RuntimeError('Original multinomial checkpoint failed; inspect replication_check.csv.')
    figure(a,b,points,fits,cv,args.output_dir)
    print('\nNative support replication:\n',fits[fits.support=='native'].to_string(index=False)); print('\nHeld-out results:\n',cv.to_string(index=False))
    print('Saved results to',args.output_dir.resolve())

if __name__=='__main__': main()
