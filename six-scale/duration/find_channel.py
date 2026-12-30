"""Identify U records that are exactly a nonconstant M sensor with identical labels."""
import argparse
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def sensor_hashes(row, root):
    raw = (root / ('TSB-AD-' + row.task) / row.file).read_bytes()
    assert sha256(raw).hexdigest() == row.csv_sha
    d = pd.read_csv(BytesIO(raw)).dropna()
    label = d.pop('Label').to_numpy('u1')
    assert len(d) == row.n and sha256(label.tobytes()).hexdigest() == row.label_hash
    result = {}
    for j in range(len(d.columns)):
        x = d.iloc[:,j].to_numpy('<f8', copy=True)
        x[x==0] = 0  # treat signed zeros as the same numeric value
        if not np.isfinite(x).all() or np.ptp(x) == 0:
            continue
        result.setdefault(sha256(x.tobytes()).hexdigest(), []).append(j)
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data', required=True, type=Path, help='Root containing TSB-AD-U and TSB-AD-M')
    directory = a.parse_args().data
    d = pd.read_csv(HERE/'inputs.csv')
    links = []
    for (source, h), v in d.groupby(['source','label_hash']):
        if v.task.nunique() < 2:
            continue
        arrays = {r.file: sensor_hashes(r, directory) for r in v.itertuples()}
        for u in v[v.task=='U'].itertuples():
            for m in v[v.task=='M'].itertuples():
                match = sorted(i for key in arrays[u.file] for i in arrays[m.file].get(key, []))
                links.append(dict(source=source, label_hash=h, U=u.file, M=m.file,
                                  match=len(match)>0, channel0=' '.join(map(str, match))))
    out = pd.DataFrame(links)
    out.to_csv(HERE/'links.csv', index=False)
    print(out.groupby('source').match.agg(['sum','size']))
    print(out[out.match].groupby('source').agg({'label_hash':'nunique','U':'nunique','M':'nunique'}))


if __name__ == '__main__':
    main()
