"""Offline audit of all five groups of evidence. Uses temporary copies."""
from pathlib import Path
import os,sys,subprocess,shutil,tempfile,hashlib,json,re
import numpy as np
import pandas as pd
from html.parser import HTMLParser

source=Path(__file__).resolve().parent
class Report(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.links=[];self.tables=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        if tag=='a':self.links.append(a['href'])
        if tag=='table':self.tables+=1

def run(root,script):
    r=subprocess.run([sys.executable,script.name],cwd=root/script.parent,capture_output=True,encoding='utf8',
        env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    if r.returncode:raise ValueError(str(script)+'\n'+r.stderr[-1500:])
    print('PASS',script,flush=True)

def content(p):return p.read_text(encoding='utf8')
def check_html(root):
    html=content(root/'index.html')
    parser=Report();parser.feed(html)
    assert len(set(parser.ids))==len(parser.ids) and parser.tables>=10
    data=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    assert len(data['rows'])==530 and len(data['traces'])==530
    assert {r['file'] for r in data['rows']}==set(data['traces'])
    assert len(set(r['id'] for r in data['rows']))==530
    assert content(root/'cases.js') in html
    for link in parser.links:
        if link.startswith('https://') or link=='#':continue
        if link.startswith('#'):
            assert link[1:] in parser.ids+[r['id'] for r in data['rows']],link
        else:assert (root/link).is_file(), link
    print('PASS',parser.tables,'tables,',len(parser.links),'links, 530 score envelopes')

def verify(tmp):
    def read(name):return pd.read_csv(tmp/name)
    for script in ['core/summarize.py','fusion/verify.py','duration/analyze.py','channels/manifest.py','channels/summarize.py','context/summarize.py','build.py']:
        run(tmp,Path(script))
    check_html(source);check_html(tmp)
    for name in ['core/groups.csv','core/files.csv','context/summary.csv','context/contrasts.csv','duration/groups.csv','duration/paired.csv','channels/groups.csv','channels/effects.csv']:
        orig=pd.read_csv(source/name)
        new=read(name)
        pd.testing.assert_frame_equal(orig,new,check_exact=False,atol=1e-7,rtol=1e-6)
    files=read('core/files.csv').set_index('file')
    dur=read('duration/files.csv').set_index('file').loc[files.index]
    for name,field in [('cal','revised'),('one','single'),('cal_sup6','support'),('six','max12_sp')]:
        np.testing.assert_allclose(files[name],dur[field]/100,atol=1e-6,rtol=0)
    np.testing.assert_allclose(files['median'],dur.duration)
    assert len(read('channels/scores.csv'))==237 and len(read('channels/long.csv'))==4
    assert len(read('fusion/extremes.csv'))==64
    assert len(read('context/fixed.csv'))==len(read('context/scores.csv'))==24
    print('PASS cross-checks and table reconstruction')
if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='mr6-',dir=source.parent) as temp:
        root=Path(temp)/'study'
        shutil.copytree(source,root,ignore=shutil.ignore_patterns('__pycache__','*.so'))
        verify(root)
