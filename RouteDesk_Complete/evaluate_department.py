"""Reproduce the fixed department holdout evaluation from the original CFPB archive."""
import csv,zipfile,gzip,hashlib,json
from pathlib import Path
import pandas as pd,numpy as np,joblib
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from prepare_data import MAPPING as PRODUCT_MAP,TEXT,normalize
from department_model import MAPPING
ROOT=Path(__file__).parent
def run(source):
    with gzip.open(ROOT/'data/evaluation_manifest.csv.gz','rt') as f:
        rows=list(csv.DictReader(f))
    manifest={r['group_id']:r for r in rows}
    texts={}
    with zipfile.ZipFile(source) as z:
        name=next(n for n in z.namelist() if n.endswith('.csv'))
        with z.open(name) as f:
            for d in pd.read_csv(f,usecols=['Product',TEXT],dtype=str,chunksize=50000):
                for product,text in d.dropna(subset=[TEXT])[['Product',TEXT]].itertuples(index=False,name=None):
                    label=PRODUCT_MAP.get(product)
                    if not label:continue
                    t=normalize(text);h=hashlib.sha256(t.encode()).hexdigest()
                    if h in manifest:
                        assert label==manifest[h]['original_category']
                        texts[h]=t
    assert len(texts)==len(manifest),'Use the original rows.csv archive'
    model=joblib.load(ROOT/'models/classifier.joblib')
    metrics=json.loads((ROOT/'models/metrics.json').read_text())
    route=json.loads((ROOT/'models/routing_metrics.json').read_text())
    test=[r for r in rows if r['split']=='test']
    X=[texts[r['group_id']] for r in test];y=np.array([r['operational_category'] for r in test])
    p=model.predict_proba(X);pred=model.classes_[p.argmax(axis=1)]
    ordered=np.sort(p,axis=1);keep=(ordered[:,-1]>=route['threshold'])&((ordered[:,-1]-ordered[:,-2])>=route['margin_threshold'])
    accuracy=float(accuracy_score(y,pred));macro=float(f1_score(y,pred,average='macro'))
    print('Overall accuracy:',accuracy,'Macro F1:',macro)
    print('Automatic routing:',int(keep.sum()),'Manual review:',int((~keep).sum()),'Routing accuracy:',float((pred[keep]==y[keep]).mean()))
    assert abs(accuracy-metrics['accuracy'])<1e-9,'Result differs from saved report'
    print(classification_report(y,pred))
if __name__=='__main__':
    import sys
    run(sys.argv[1])
