"""Check archived accuracy pairs and timing medians without ML dependencies."""
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

root = Path(__file__).resolve().parent

def read(path):
    return list(map(json.loads, (root / path).read_text().splitlines()))

def table(name):
    with (root / 'results' / name).open(newline='') as stream:
        return list(csv.DictReader(stream))

def check(condition, key):
    if not condition:
        raise ValueError(f'Unexpected result for {key}')

pairs = table('paired_accuracy.csv')
check(len(pairs) == 63, 'pair count')
for name, path, expected in [
    ('H+RY', 'QSVM_Matched_Revision/matched_hry_attempts.jsonl', (72.52,55.24,17.29,2.98)),
    ('ZZ', 'QSVM_Matched_ZZ_MNIST/matched_zz_attempts.jsonl', (54.19,51.24,2.95,2.73))
]:
    rows = read(path)
    scores = {(r.get('components',2),r['size'],r['seed'],r['scale']):100*r['accuracy']
              for r in rows if r.get('backend') == 'qiskit_states' and r['status']=='pass'}
    keys = {(q,n,s) for q in ([2,4] if name=='H+RY' else [2])
            for n in (300,500,700) for s in range(42,49)}
    points = []
    for row in pairs:
        if row['map'] != name:
            continue
        key = tuple(int(row[k]) for k in ('qubits','size','seed'))
        keys.remove(key)
        a,b = (scores[key+(scale,)] for scale in ('1x','pi'))
        for col,value in zip(('accuracy_1x','accuracy_pi','drop_pp'),(a,b,a-b)):
            check(abs(float(row[col])-value)<1e-8, (name,key,col))
        if key[:2]==(2,700):
            points.append((a,b,a-b))
    check(not keys, keys)
    x,y,d = zip(*points)
    actual = tuple(round(v,2) for v in (mean(x),mean(y),mean(d),stdev(d)))
    check(actual==expected, (name,actual))
    print(name, actual)
    if name=='H+RY':
        baseline = [r['accuracy'] for r in rows if r.get('backend')=='RBF'
                    and r['size']==700 and r.get('components',2)==2]
        check(len(baseline)==7 and round(100*mean(baseline),2)==99.43, 'RBF')

logs = read('QSVM_Runtime_Benchmark/runtime.jsonl')
timings = table('timing_summary.csv')
keys = {(m,n,f) for m in ('H+RY','ZZ') for n in (300,500,700)
        for f in ('Qiskit','PennyLane','Cirq')}
for row in timings:
    key = row['map'],int(row['size']),row['backend']
    keys.remove(key)
    runs = [r['total_seconds'] for r in logs if r['status']=='pass'
            and (r.get('map'),r['size'],r['backend'])==key]
    check(len(runs)==3 and abs(median(runs)-float(row['median']))<1e-8,key)
    if key[1]==700:
        print(key, f'{median(runs):.4f}')
check(not keys, keys)
print('Verified 63 accuracy pairs, the RBF baseline and 18 timing medians.')
