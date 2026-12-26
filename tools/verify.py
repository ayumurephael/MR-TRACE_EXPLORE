"""Rebuild from archived scores in a temporary directory. No model or network needed."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, zipfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FAMILIES = {'slotclean': 21, 'transport': 32, 'response': 20, 'poly': 28}


def require(value, message):
    if not value:
        raise ValueError(message)


def csv_equal(a, b):
    def read(p):
        with p.open(encoding='utf-8-sig', newline='') as f:
            return list(csv.reader(f))
    x, y = read(a), read(b)
    require(len(x) == len(y), f'{a.name}: different row counts')
    for idx, (r, t) in enumerate(zip(x, y), 1):
        require(len(r) == len(t), f'{a.name}, row {idx}: different field counts')
        for i, (u, v) in enumerate(zip(r, t), 1):
            if u != v:
                require(math.isclose(float(u), float(v), abs_tol=1e-10, rel_tol=1e-10),
                        f'{a.name}, row {idx}, column {i}: {u} vs {v}')


def run(work, script, *args):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', EXPLORE_WORKSPACE=str(work))
    subprocess.run([sys.executable, '-B', str(ROOT/script), *args], check=True, env=env,
                   cwd=ROOT, stdout=subprocess.DEVNULL)


def unpack(work, tag):
    target = work / tag
    target.mkdir()
    shutil.copyfile(RESULTS/tag/'dev-choice.json', target/'dev-choice.json')
    with zipfile.ZipFile(RESULTS/tag/'records.zip') as pack:
        paths = pack.namelist()
        require(len(set(paths)) == len(paths) == 589, f'{tag}: incomplete or duplicate record')
        for name in paths:
            require(re.fullmatch(r'(dev|eval)/[^/:\\]+\.csv\.json', name), 'unexpected archive path')
            path = target/name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(pack.read(name))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write-report', action='store_true', help='replace report.html after rebuilding')
    args = ap.parse_args()
    manifest = ROOT/'SHA256SUMS'
    if manifest.is_file() and not args.write_report:
        for line in manifest.read_text(encoding='utf-8').splitlines():
            h, name = line.split('  ', 1)
            require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == h, name)
        print('File digests OK', flush=True)
    with tempfile.TemporaryDirectory(prefix='mrtrace-') as tmp:
        work = Path(tmp)
        shutil.copyfile(RESULTS/'files.json', work/'files.json')
        run(work,'rates/verify.py')
        print('Scale-fusion tables OK',flush=True)
        for tag, count in FAMILIES.items():
            unpack(work, tag)
            run(work,'tools/paired.py',tag,'--split','both')
            out = work/(tag+'-paired')
            for f in ['summary.csv','sources.csv']:
                csv_equal(RESULTS/tag/f, out/f)
            expected, actual = [json.loads((path/'summary.json').read_bytes()) for path in (RESULTS/tag,out)]
            for split in ['dev','eval']:
                sc = actual['splits'][split]
                require(sc['checksum']==expected['splits'][split]['checksum'],f'{tag} {split}: row checksum differs')
                require(len(sc['arms']) == count+1, f'{tag}: wrong controls')
            print(f'{tag}: {count} controls, 59 development and 530 evaluation files OK',flush=True)
        run(work,'tools/controls.py')
        run(work,'tools/render.py')
        for name in ['summary-132','per-file','summary-withheld','paired-controls','source-withheld']:
            csv_equal(RESULTS/(name+'.csv'),work/(name+'.csv'))
        page=(work/'report.html').read_bytes()
        if args.write_report:
            (ROOT/'report.html').write_bytes(page)
        else:
            require((ROOT/'report.html').read_bytes()==page,'report.html differs')
        print('All comparisons, held-out source checks, and offline report OK')


if __name__=='__main__':
    main()
