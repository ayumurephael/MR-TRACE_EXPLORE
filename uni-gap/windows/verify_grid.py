"""Cross-check the acceleration code against TSB-AD for low-cost real and edge cases."""
from pathlib import Path
import argparse,hashlib,io
import numpy as np
import pandas as pd
from TSB_AD.evaluation.basic_metrics import generate_curve
from vusgrid import grade_many

HERE=Path(__file__).resolve().parent
def main(a):
    d=pd.read_csv(HERE/'manifest.csv')
    d['cost']=d.n*(d.period+1)
    records=[]
    def test(name,y,v,period):
        fast=grade_many(y,{'raw':v},int(period))['raw']
        reference=generate_curve(y,v,int(period),version='opt',thre=250)[-1]
        assert abs(fast-reference)<1.e-10
        records.append(dict(file=name,n=len(y),period=period,ours=fast,official=reference,error=abs(fast-reference)))
    for r in d.nsmallest(8,'cost').itertuples(index=False):
        raw=(a.data/'TSB-AD-U'/r.file).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r.sha
        y=pd.read_csv(io.BytesIO(raw)).dropna().Label.to_numpy('i')
        v=np.load(a.cache/(Path(r.file).stem+'.npz'))['s1'].astype('d')
        test(r.file,y,v,int(r.period))
    y=np.zeros(501,'i')
    y[0]=y[2]=y[5]=y[-1]=1
    y[25:71]=y[399:405]=1
    for arr_tag,v in [('constant',np.ones(501)),('ties',np.arange(501)%13)]:
        test(arr_tag,y,v.astype(float),37)
    out=pd.DataFrame(records)
    out.to_csv(a.out,index=False)
    print(len(out),out.error.max())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'metric_parity.csv')
    main(p.parse_args())
