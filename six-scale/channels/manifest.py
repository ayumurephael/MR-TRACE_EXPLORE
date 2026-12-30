"""Select fixed intervention files without reading detector scores.
Input candidates.csv is the metadata-only test manifest restricted to eligible records.
"""
from pathlib import Path
import hashlib
import pandas as pd

def choose(frame):
    u = frame.query("split=='U' and 2048<=n<=16384").copy()
    u['group'] = pd.cut(u.median_duration,[0,1,32,128,float('inf')],
                        labels=['singleton','brief','medium','sustained'])
    m = frame.query("split=='M' and n<=16384 and channels in [3,25,55]").copy()
    m['group'] = 'multivariate'
    def selection(subset, k):
        ranked = subset.file.map(lambda f: hashlib.sha256(('MR-TRACE-19k '+f).encode()).hexdigest())
        return subset.loc[ranked.sort_values().index[:k]]
    blocks = [selection(g,6) for _,g in u.groupby('group',observed=True)]
    blocks += [selection(g,11 if c==3 else 6) for c,g in m.groupby('channels')]
    return pd.concat(blocks,ignore_index=True)[['file','split','group','sha256','n','channels','period']]

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    sample = choose(pd.read_csv(base/'candidates.csv'))
    assert len(sample)==47 and sample.equals(pd.read_csv(base/'cases.csv'))
    print('Manifest verified. %d files, %d unique.'%(len(sample),sample.sha256.nunique()))
