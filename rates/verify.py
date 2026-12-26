"""Verify run consistency using the standard library and independent reduction order."""
import csv,math,hashlib,json
from pathlib import Path
from statistics import fmean
Q=Path(__file__).resolve().parent
def read(name):
    with (Q/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(name):return json.loads((Q/name).read_bytes())
def check(a,b):assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12),(a,b)
def means(items,key,value):
    groups={}
    for item in items:groups.setdefault(item[key],[]).append(float(item[value]))
    return fmean(fmean(v) for v in groups.values())
plan=load('plan.json'); selection=load('selection.json')
if not __debug__:
    raise RuntimeError("Run without -O, assertions form the validation checks.")
import argparse
args=argparse.ArgumentParser(description=__doc__)
args.add_argument('--metric',type=Path,default=Q.parent/'model/vusgrid.py',
                  help='Path to the released copy of vusgrid.py')
metric=args.parse_args().metric
packaged={name:Q/name for name in ['operators.py','manifest.csv','measure.py']}
packaged['vusgrid.py']=metric
historical={'index.json','cache_data.py','MR_TRACE.py'}
expected={Path(k.replace(chr(92),'/')).name:v for k,v in plan['code'].items()}
assert set(expected)==set(packaged)|historical
for name,path in packaged.items():
    assert sha(path)==expected[name],f'Hash mismatch in {name}'
print('Validated four local plan hashes. Historical dependencies unavailable here:', ', '.join(sorted(historical)))
manifest=read('manifest.csv')
assert len(manifest)==589
for task in 'UM':
    for key in ['csv_sha','obs_sha','group']:
        dev={x[key] for x in manifest if x['task']==task and x['split']=='dev'}
        eva={x[key] for x in manifest if x['task']==task and x['split']=='eva'}
        assert not dev.intersection(eva)
assert sha(Q/'dev.csv')==selection['dev_sha'] and sha(Q/'plan.json')==selection['plan_sha']
summary={(r['split'],r['task'],r['recipe']):r for r in read('summary.csv')}
methods=['published',*plan['methods']]
assert len(summary)==len(methods)*4==128
pairs={};release={}
for s,n1,n2 in [('dev',47,12),('eva',350,180)]:
    allrows=read(s+'.csv')
    index={(r['task'],r['file']):r for r in manifest if r['split']==s}
    assert len(index)==len(allrows)==n1+n2
    for r in allrows:
        meta=index[r['task'],r['file']]
        assert all(meta[k]==r[k] for k in ['split','source','n','csv_sha','obs_sha','group'])
        if int(meta['period']):assert int(meta['period'])==int(r['period'])
    for d,n in [('U',n1),('M',n2)]:
        b=[r for r in allrows if r['task']==d]
        assert len(b)==len(set(r['file'] for r in b))==n
        assert all(0<=float(r[m])<=1 for m in methods for r in b)
        if s=='eva':
            for r in b:check(r['ref'],r['published'])
        for m in methods:
            a=summary[s,d,m]
            check(a['file_mean'],fmean(float(r[m]) for r in b))
            check(a['source_macro'],means(b,'source',m))
            check(a['unique_macro'],means(b,'obs_sha',m))
            for metric in ['source','file']:
                f={'source':'source_macro','file':'file_mean'}[metric]
                change=float(a[f])-float(summary[s,d,'published'][f])
                check(change,a[metric+'_gain'])
                if s=='dev':pairs[d,m,metric]=change
        release[s,d]=float(summary[s,d,'published']['file_mean'])
        direct=float(summary[s,d,'max12_sp']['file_mean'])
        new=float(summary[s,d,'residual']['file_mean'])
        print(s,d,'decoder',100*(new-direct),'calibration',100*(release[s,d]-direct),'total',100*(new-release[s,d]))
key=lambda m:(-min(pairs[d,m,'source'] for d in 'UM'),-fmean(pairs[d,m,'file'] for d in 'UM'),m)
assert [r['recipe'] for r in read('dev_order.csv')]==sorted(plan['methods'],key=key)
assert min(plan['methods'],key=key)==selection['top']['recipe']=='residual'
assert selection['retain_published'] and all(pairs['M',m,'source']<0 for m in plan['methods'])
assert not any(all(float(summary['eva',d,m]['file_gain'])>0 for d in 'UM') for m in plan['methods'])
for t,expected in [('M',.5579148541509298),('U',.5082831166155869)]:check(release['eva',t],expected)
attr={r['group']:r for r in read('attribution.csv')}
for g1,g2 in [('triggered','not_triggered'),('GHL','without_GHL')]:
    check(float(attr[g1]['official_contribution'])+float(attr[g2]['official_contribution']),attr['all']['delta'])
rates=read('triggered_rates.csv')
identifiers={r['file'] for r in rates}
assert len(identifiers)==55 and len(rates)==330
assert {(r['file'],int(r['scale'])) for r in rates}=={(f,s) for f in identifiers for s in (1,2,4,8,16,32)}
ms=[r for r in read('eva.csv') if r['task']=='M']
assert identifiers.issubset({r['file'] for r in ms})
for name,group in [('all', ms),('triggered',[r for r in ms if r['file'] in identifiers]),
                   ('not_triggered',[r for r in ms if r['file'] not in identifiers]),
                   ('GHL',[r for r in ms if r['source']=='GHL']),
                   ('without_GHL',[r for r in ms if r['source']!='GHL'])]:
    assert len(group)==int(attr[name]['count'])
    gain=[float(r['published'])-float(r['max12_sp']) for r in group]
    check(fmean(gain),attr[name]['delta'])
    check(sum(gain)/len(ms),attr[name]['official_contribution'])
assert len([r for r in rates if r['source']=='GHL'])==23*6
for r in rates:
    if r['source']=='GHL':assert int(r['supported'])==int(int(r['scale'])<=8)
    if not int(r['supported']):
        for p in ('positive','normal'):check(r[p+'_before'],r[p+'_after'])
grad=load('torch_test.json')
assert grad['cases']==341 and grad['max_abs_forward_error']<1e-12 and all(grad['gradchecks'].values())
print('OK. Available input hashes, split sizes, 128 summaries, development lock, attribution closure, and gradient checks verified.')
