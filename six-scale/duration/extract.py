"""Rebuild inputs.csv from prior frozen 19k tables and original labels.

This file is optional. analyze.py needs only the checked-in inputs.csv.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd


def metadata(item):
    row, root = item
    raw = (root / ('TSB-AD-' + row.task) / row.file).read_bytes()
    assert sha256(raw).hexdigest() == row.csv_sha
    df = pd.read_csv(BytesIO(raw), usecols=['Label'])
    if len(df) != row.n or df.Label.isna().any():
        df = pd.read_csv(BytesIO(raw)).dropna()
    y = df.Label.to_numpy('u1')
    assert len(y) == row.n and set(y) == {0, 1}
    tr = np.diff(y.astype(np.int8), prepend=0, append=0)
    begin, end = np.where(tr == 1)[0], np.where(tr == -1)[0]
    d = end - begin
    return dict(task=row.task, file=row.file, label_hash=sha256(y.tobytes()).hexdigest(),
                pos=int(y.sum()), rate=y.mean(), events=len(d), duration=np.median(d),
                duration_weighted=(d.astype(float)**2).sum()/d.sum(),
                duration_max=d.max(), n1=(d==1).sum(), n32=(d<=32).sum(),
                share1=(d==1).sum()/d.sum(), share32=d[d<=32].sum()/d.sum(),
                share128=d[d>128].sum()/d.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eva', type=Path, required=True, help='neural-rates/eva.csv')
    p.add_argument('--block', type=Path, required=True, help='Block-Support/results/')
    p.add_argument('--data', type=Path, required=True, help='Root containing TSB-AD-U and TSB-AD-M')
    p.add_argument('--output', type=Path, default=Path(__file__).with_name('inputs.csv'))
    a = p.parse_args()
    d = pd.read_csv(a.eva)
    assert d.groupby('task').size().to_dict() == {'U':350,'M':180}
    e = pd.concat([pd.read_csv(a.block/f'{split}_files.csv') for split in 'UM'])
    support = e[e.method == 'guard8_768_lin'][['task','file','new']].rename(columns={'new':'support'})
    e = e[e.method == 'native'][['task','file','source','n','sha','channels','eligible','branch','old','new']]
    d = d.merge(e, on=['task','file','source','n'], validate='1:1')
    assert len(d) == 530 and (d.csv_sha == d.sha).all()
    assert np.max(np.abs(d.old / 100 - d.published)) < 1e-10
    with ThreadPoolExecutor(3) as pool:
        events = pd.DataFrame(pool.map(metadata, [(row, a.data) for row in d.itertuples()]))
    d = d.merge(events, on=['task','file'], validate='1:1')
    cols = ['task','source','file','n','period','csv_sha','obs_sha','group','channels','eligible',
            'branch','single','linear_sp','max12_sp','published','revised','support',*list(events.columns[2:])]
    d = d.merge(support, on=['task','file'], validate='1:1')
    assert len(d) == 530
    d['support'] /= 100
    d['revised'] = d.new / 100
    d[cols].sort_values(['task','file']).to_csv(a.output, index=False)
    print(d.groupby('task')[['single','linear_sp','max12_sp','published','revised']].mean())


if __name__ == '__main__':
    main()
