"""Robustness checks for context and normalization, independent of any model choice."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def delta(x):
    return pd.DataFrame(dict(
        native=x.tr_native-x.mr_native,
        mr_long_window=x.mr_r_long-x.mr_r_overlap,
        tr_long_window=x.tr_z_long-x.tr_z_overlap,
        mr_z_scope=x.mr_global_z-x.mr_local_z,
        mr_iqr_scope=x.mr_global_iqr-x.mr_local_iqr,
        tr_z_scope=x.tr_global_z-x.tr_local_z,
        tr_iqr_scope=x.tr_global_iqr-x.tr_local_iqr,
        matched_long_z=x.tr_z_long-x.mr_z_long,
        matched_short_local_iqr=x.tr_r_overlap-x.mr_r_overlap))*100

def main(path):
    frame=pd.read_csv(path/'normalization.csv').merge(pd.read_csv(path/'results.csv'),on='file',validate='1:1')
    x=frame.merge(pd.read_csv(path/'reference_shift.csv'),on='file',validate='1:1')
    assert len(x)==350
    sig=x.merge(pd.read_csv(path/'groups.csv'),on='file',validate='1:1')
    assert len(sig)==350
    measures=delta(sig)
    strict=measures.groupby([sig.obs_sha,sig.label_hash]).mean()
    by_signal=measures.groupby(sig.obs_sha).mean()
    duplicate_control=pd.DataFrame({'files_350':measures.mean(),'unique_signal_label':strict.mean(),'unique_signal':by_signal.mean()})
    duplicate_control.to_csv(path/'duplicate_control.csv',float_format='%.9f')
    rows=[]
    for grp,part in [('all',x),('any_half',x[x.overlap_majority>0]),('never_half',x[x.overlap_majority==0])]:
        d=delta(part)
        pooled=d.groupby(part.source).mean()
        corr=d.rank().corrwith(part.relative_attenuation.rank())
        for col in d:
            lso=pd.Series({s:d.loc[part.source!=s,col].mean() for s in pooled.index})
            rows.append(dict(group=grp,contrast=col,files=len(part),sources=len(pooled),
                  mean=d[col].mean(),median=d[col].median(),source_balanced=pooled[col].mean(),
                  positive_sources=(pooled[col]>1.e-10).sum(),n_source_zero=(pooled[col].abs()<=1.e-10).sum(),
                  omit_min=lso.idxmin(),without_min=lso.min(),omit_max=lso.idxmax(),without_max=lso.max(),
                  rho_input_attenuation=corr[col]))
    pd.DataFrame(rows).to_csv(path/'sensitivity.csv',index=False,float_format='%.9f')
    upper=x[x.overlap_majority>0]
    lower=x[x.overlap_majority==0]
    within=delta(upper).groupby(upper.source).mean().subtract(delta(lower).groupby(lower.source).mean()).dropna()
    within.insert(0,'n_any_half',upper.groupby('source').size())
    within.insert(1,'n_never_half',lower.groupby('source').size())
    within.to_csv(path/'within_source.csv',float_format='%.9f')
    # Summaries of inputs alone. Every observation has the same file weight.
    inputs=['center_drift_pos','center_drift_neg','global_abs_pos','global_abs_neg','local_abs_pos','local_abs_neg','relative_attenuation','fallback_pos','clip_pos']
    inp=x[inputs].groupby((x.overlap_majority>0).rename('any_half')).median()
    inp.to_csv(path/'reference_medians.csv',float_format='%.9f')
    print('Common sources',len(within))
    print(within.drop(columns=['n_any_half','n_never_half']).mean().round(3))
    print(pd.DataFrame(rows).query('group=="all"')[['contrast','mean','median','source_balanced','without_min','without_max']].round(3))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--path',type=Path,default=HERE)
    main(p.parse_args().path)
