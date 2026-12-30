"""Check the archived study without a GPU. No credentials or external data needed."""
from pathlib import Path
import numpy as np,pandas as pd, json, hashlib, subprocess, sys,re, tempfile,shutil
from html.parser import HTMLParser
R=Path(__file__).resolve().parent
def read(name):return pd.read_csv(R/name)
class Check(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set();self.targets=set();self.tables=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids
            self.ids.add(a['id'])
        if tag=='table':self.tables+=1
        if tag=='a':
            ref=a['href']
            if ref.startswith('#'):self.targets.add(ref[1:])
            elif not ref.startswith('https://'):assert (R/ref).is_file(),ref
def main():
    core=read('files.csv')
    assert core.file.is_unique and len(core)==350 and core.n.sum()==18160361
    assert core.pos.sum()==808453 and core.events.sum()==16308
    assert core.pub_mr.notna().sum()==349 and core.pub_uni.notna().sum()==349
    assert core.loc[core.pub_mr.isna(),'file'].item().startswith('277_NEK')
    np.testing.assert_allclose(core[['mr','uni','multi','pub_mr','pub_uni','tr_published']].mean(),
                               [.4052082,.4907,.43334,.446949,.524629,.522359],atol=1e-6)
    np.testing.assert_allclose(core[["checkpoint_stack","window_grid","normalization","native_execution"]].sum(axis=1),
                              100*(core.tr_native-core.mr_native),atol=1e-7)
    assert core.dense.sum()==65
    assert core[['obs_sha','label_hash']].drop_duplicates().shape[0]==336
    assert len(read('network/scores_all.csv'))==350
    assert read('network/scores_all.csv').route_max.max()==0
    assert read('windows/metric_parity.csv').error.max()<1e-12
    assert len(read('training/univariate.csv.gz'))==65250
    assert len(read('probe/injections.csv.gz'))==11520 and len(read('probe/phase.csv'))==1152
    assert len(read('probe/plateau.csv'))==288 and len(read('probe/local8.csv.gz'))==6865
    k=read('probe/events.csv.gz')
    assert (k.length==1).sum()==11536 and len(k)==16308
    assert (k.stop-k.start==k.length).all()
    data=(R/'index.html').read_text(encoding='utf8')
    check=Check();check.feed(data);assert check.targets<=check.ids and check.tables>=10
    rows=json.loads(data.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    assert len(rows)==len({r['id'] for r in rows})==350
    for row,v in zip(rows,core.itertuples()):
        assert row['file']==v.file and abs(row['mr']-100*v.mr)<1e-6 and abs(row['tr']-100*v.uni)<1e-6
        assert sum(h-l for l,h in row['runs'])==v.pos
        assert 0<=row['l']<=row['a']<row['b']<=row['h']<=v.n
        for name in ['full','zoom','ranks']:assert np.isfinite(np.asarray(row[name])).all()
    for f in R.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
    # Regenerate in an isolated copy. Numeric CSV checks allow library version differences.
    with tempfile.TemporaryDirectory() as td:
        b=Path(td)/'study';shutil.copytree(R,b)
        subprocess.run([sys.executable,'-B',str(b/'build.py')],check=True,stdout=subprocess.DEVNULL)
        for s in ['groups.csv','files.csv','intervals.csv']:
            pd.testing.assert_frame_equal(read(s),pd.read_csv(b/s),check_exact=False,atol=1e-7,rtol=1e-7)
        print('Rebuilt page byte-identical:',(b/'index.html').read_bytes()==(R/'index.html').read_bytes())
    print('PASS: 350 files, 16308 events,',check.tables,'tables and all local links.')
if __name__=='__main__':main()
