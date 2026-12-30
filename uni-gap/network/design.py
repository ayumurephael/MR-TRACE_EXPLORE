"""Select a balanced diagnostic subset independently of model scores."""
from pathlib import Path
import hashlib
import pandas as pd
HERE=Path(__file__).resolve().parent

def choose(candidates):
    x=candidates[(candidates.n<=65536)&(candidates.split=='U')].copy()
    x['key']=x.file.map(lambda s:hashlib.sha256(('uni19k-network/'+s).encode()).hexdigest())
    x=x.sort_values('key').drop_duplicates('sha256')
    x['source']=x.file.str.split('_').str[1]
    x['band']=pd.cut(x.median_duration,[0,1,32,128,512,1e9],labels=['point','short','medium','long','verylong'])
    x['level']=x.groupby(['band','source'],observed=True).cumcount()
    x=x.sort_values(['level','key']).groupby('band',observed=True).head(15)
    x['order']=x.groupby('band',observed=True).cumcount()
    x=x.sort_values(['order','band'])
    assert len(x)==75
    return x.drop(columns=['key','level','order'])
if __name__=='__main__':
    x=choose(pd.read_csv(HERE/'candidates.csv'))
    x.to_csv(HERE/'cases.csv',index=False)
    print(len(x),x.source.nunique(),x.n.sum(),x.n.max())
    print(x.groupby('band',observed=True).n.sum())
    all_files=pd.read_csv(HERE/'candidates.csv')
    all_files['source']=all_files.file.str.split('_').str[1]
    all_files['band']=pd.cut(all_files.median_duration,[0,1,32,128,512,1e9],labels=['point','short','medium','long','verylong'])
    all_files.sort_values(['n','file'],ascending=[False,True]).to_csv(HERE/'all_cases.csv',index=False)
