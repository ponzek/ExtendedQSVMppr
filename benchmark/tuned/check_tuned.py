"""Run from the input directory containing MNIST, original logs and follow-up results."""
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path


import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import hry
import zz

with open('QSVM_Matched_Revision/matched_hry_attempts.jsonl') as bundle:
    logs = [json.loads(line) for line in bundle]
splits = {r['seed']: (r['train_ids'], r['test_ids']) for r in logs
          if r['status'] == 'split' and r['size'] == 700 and r.get('components', 2) == 2}
checksum = hashlib.sha256(Path('mnist.npz').read_bytes()).hexdigest()
assert checksum in {r.get('dataset_sha256') for r in logs}
with np.load('mnist.npz') as data:
    images = np.concatenate([data['x_train'], data['x_test']]).reshape(-1, 784)
    labels = np.concatenate([data['y_train'], data['y_test']])
with open('results/selected_scales.csv', newline='') as source:
    selected = list(csv.DictReader(source))
assert len(selected) == 14
maps = {
    'H+RY': (hry.qiskit_states, hry.pennylane_states, hry.cirq_states),
    'ZZ': (lambda x: np.asarray([zz.qiskit(z) for z in x]),
           lambda x: np.asarray([zz.pennylane(z, True) for z in x]),
           lambda x: np.asarray([zz.cirq_state(z, True) for z in x])),
}
out = Path(__file__).resolve().parent
packages = ('qiskit','pennylane','cirq-core','numpy','scikit-learn')
(out/'environment.json').write_text(json.dumps({'dataset_sha256': checksum,
    'versions': {name: version(name) for name in packages}, 'kernel_tolerance': 1e-10}, indent=2))
fields = ['map','seed','scale','framework','accuracy','train_kernel_error',
          'test_kernel_error','prediction_differences_vs_qiskit','matches_numpy_accuracy']
with (out/'tuned_framework_results.csv').open('w', newline='') as output:
    writer = csv.writer(output)
    writer.writerow(fields)
    for row in selected:
        name, seed, scale = row['map'], int(row['seed']), float(row['scale'])
        train, test = splits[seed]
        scaler = StandardScaler()
        pca = PCA(n_components=2, random_state=seed)
        a = pca.fit_transform(scaler.fit_transform(images[train]))
        b = pca.transform(scaler.transform(images[test]))
        for framework, simulate in zip(('Qiskit','PennyLane','Cirq'), maps[name]):
            vectors = simulate(np.concatenate((a,b)) * scale)
            u, v = vectors[:len(a)], vectors[len(a):]
            k, t = abs(u.conj() @ u.T)**2, abs(v.conj() @ u.T)**2
            pred = SVC(kernel='precomputed').fit(k, labels[train]).predict(t)
            if framework == 'Qiskit':
                ref_k, ref_t, ref_pred = k, t, pred
            accuracy = np.mean(pred == labels[test])
            writer.writerow([name, seed, scale, framework, accuracy,
                np.max(abs(k-ref_k)), np.max(abs(t-ref_t)), np.count_nonzero(pred!=ref_pred),
                bool(np.isclose(accuracy,float(row['test_accuracy']),rtol=0,atol=1e-12))])
            output.flush()
        print(name, seed, scale, flush=True)
