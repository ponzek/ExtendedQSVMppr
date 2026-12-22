import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

source = Path(sys.argv[1])
out = Path(__file__).resolve().parent

def read_log(archive, member):
    with (source / archive / member).open() as bundle:
        return [json.loads(line) for line in bundle]

logs = {
    'H+RY': read_log('QSVM_Matched_Revision', 'matched_hry_attempts.jsonl'),
    'ZZ': read_log('QSVM_Matched_ZZ_MNIST', 'matched_zz_attempts.jsonl'),
}
timing = pd.DataFrame([r for r in read_log('QSVM_Runtime_Benchmark', 'runtime.jsonl')
                       if r['status'] == 'pass'])
paired, predictions, splits = [], {}, {}
for name, rows in logs.items():
    scores = {}
    for r in rows:
        r = {'components': 2, **r}
        if r.get('components') not in (2, 4):
            continue
        if r['status'] == 'split' and r['components'] == 2 and r['size'] == 700:
            key = r['seed']
            indices = (r['train_ids'], r['test_ids'])
            assert key not in splits or splits[key] == indices
            splits[key] = indices
        if r['status'] == 'pass' and r.get('backend') == 'qiskit_states':
            key = (r['components'], r['size'], r['seed'], r['scale'])
            assert key not in scores or scores[key]['predictions'] == r['predictions']
            scores[key] = r
            if key[:2] == (2, 700):
                predictions[name, key[2], key[3]] = r['predictions']
    for (qubits, size, seed, scale), row in sorted(scores.items()):
        if scale == '1x':
            a, b = 100 * row['accuracy'], 100 * scores[qubits, size, seed, 'pi']['accuracy']
            paired.append((name, qubits, size, seed, a, b, a-b))
p = pd.DataFrame(paired, columns=['map','qubits','size','seed','accuracy_1x','accuracy_pi','drop_pp'])
p.to_csv(out/'paired_accuracy.csv', index=False)
summary = p.groupby(['map','qubits','size']).drop_pp.agg(['count','mean','std','min','max'])
assert len(summary) == 9 and (summary['count'] == 7).all()
summary.to_csv(out/'paired_summary.csv')
timing.to_csv(out/'timing_repeats.csv', index=False)
ts = timing.groupby(['map','size','backend']).total_seconds.agg(['count','median','min','max'])
assert len(ts) == 18 and (ts['count'] == 3).all()
ts.to_csv(out/'timing_summary.csv')
overlap = [(i,j,len(set(a)&set(c)),len(set(b)&set(d)))
           for (i,(a,b)),(j,(c,d)) in combinations(sorted(splits.items()),2)]
pd.DataFrame(overlap,columns=['seed_a','seed_b','train_overlap','test_overlap']).to_csv(out/'split_overlap.csv',index=False)

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1,2,figsize=(7.2,3.5),sharey=True,layout='constrained')
for name, ax in zip(logs,axes):
    for row in p[(p['map']==name)&(p.qubits==2)&(p['size']==700)].itertuples():
        ax.plot([0,1],[row.accuracy_1x,row.accuracy_pi], '.-', color='#23678b',alpha=.55)
    ax.set(xticks=[0,1],xticklabels=['1×','π×'],xlabel='Angle multiplier', title=name)
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Held-out accuracy (%)')
fig.savefig(out/'paired_accuracy.pdf')
plt.close(fig)
fig, axes = plt.subplots(1,2,figsize=(8,3.6),sharey=True,layout='constrained')
for name, ax in zip(logs,axes):
    for backend,color in zip(['Qiskit','PennyLane','Cirq'],['#23678b','#a44722','#287a5a']):
        d = timing[(timing['map']==name)&(timing.backend==backend)]
        ax.scatter(d['size'],d.total_seconds,alpha=.4,color=color)
        m=d.groupby('size').total_seconds.median()
        ax.plot(m.index,m,'o-',color=color,label=backend)
    ax.set(xticks=[300,500,700],xlabel='Training examples',title=name)
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Wall-clock time (s)')
axes[1].legend(frameon=False)
fig.savefig(out/'runtime_repeats.pdf')
plt.close(fig)

with np.load(source/'mnist.npz') as mnist:
    assert hashlib.sha256((source/'mnist.npz').read_bytes()).hexdigest() == '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
    X = np.concatenate([mnist['x_train'],mnist['x_test']]).reshape(-1,784)
    y = np.concatenate([mnist['y_train'],mnist['y_test']])

def preprocess(a,b,seed):
    scaler = StandardScaler()
    train = scaler.fit_transform(X[a])
    pca = PCA(n_components=2, random_state=seed)
    return pca.fit_transform(train), pca.transform(scaler.transform(X[b]))

def states(z, name):
    x0,x1=z.T
    if name == 'H+RY':
        v0=np.array([np.cos(x0/2)-np.sin(x0/2),np.cos(x0/2)+np.sin(x0/2)]).T / np.sqrt(2)
        v1=np.array([np.cos(x1/2)-np.sin(x1/2),np.cos(x1/2)+np.sin(x1/2)]).T / np.sqrt(2)
        return (v0[:,:,None]*v1[:,None,:]).reshape(-1,4)
    h = np.array([[1,1],[1,-1]]) / np.sqrt(2)
    hh = np.kron(h,h)
    pair = 2*(np.pi-x0)*(np.pi-x1)
    phase = np.exp(1j*np.column_stack([np.zeros(len(z)), 2*x1+pair, 2*x0+pair, 2*(x0+x1)]))
    return ((0.5*phase)@hh) * phase

def kernels(a,b,scale,name):
    u,v=states(a*scale,name),states(b*scale,name)
    return abs(u.conj()@u.T)**2, abs(v.conj()@u.T)**2

def predict(k,t,labels):
    return SVC(kernel='precomputed').fit(k,labels).predict(t)

diag, sweep, selection = [], [], []
scales = [0.05,0.1,0.25,0.5,1.,2.,np.pi]
for seed,(train,test) in sorted(splits.items()):
    train,test=np.array(train),np.array(test)
    a,b=preprocess(train,test,seed)
    mask=y[test,None]==y[train]
    folds=[(preprocess(train[i],train[j],seed),y[train[i]],y[train[j]])
           for i,j in StratifiedKFold(5,shuffle=True,random_state=seed).split(train,y[train])]
    for name in logs:
        for scale,label in [(1.,'1x'),(np.pi,'pi')]:
            k,t=kernels(a,b,scale,name)
            pred=predict(k,t,y[train])
            mismatch=np.count_nonzero(pred!=predictions[name,seed,label])
            assert mismatch == 0, (name, seed, label, mismatch)
            assert np.all(np.isfinite(t))
            same=t[mask].mean()
            different=t[~mask].mean()
            diag.append((seed,name,label,same,different,same-different,mismatch))
        cv_scores=[]
        for scale in scales:
            vals=[np.mean(predict(*kernels(u,v,scale,name),labels)==truth)
                  for (u,v),labels,truth in folds]
            cv_scores.append(np.mean(vals))
            sweep.extend((seed,name,scale,i+1,score) for i,score in enumerate(vals))
        best=np.argmax(cv_scores)
        pred=predict(*kernels(a,b,scales[best],name),y[train])
        selection.append((seed,name,scales[best],cv_scores[best],np.mean(pred==y[test])))
diagnostic = pd.DataFrame(diag, columns=['seed','map','scale','same_class','different_class','gap','prediction_mismatches'])
diagnostic.to_csv(out/'kernel_diagnostic.csv',index=False)
pd.DataFrame(sweep,columns=['seed','map','scale','fold','validation_accuracy']).to_csv(out/'scale_validation.csv',index=False)
selected=pd.DataFrame(selection,columns=['seed','map','scale','cv_accuracy','test_accuracy'])
selected.to_csv(out/'selected_scales.csv',index=False)
print(summary)
print(ts.loc[pd.IndexSlice[:,700,:],:])
print(diagnostic.groupby(['map','scale'])[['same_class','different_class','gap']].mean())
print(selected.to_string(index=False))
print(selected.groupby('map').test_accuracy.agg(['mean','std']))
print('Test overlap range:',min(row[3] for row in overlap),max(row[3] for row in overlap))
