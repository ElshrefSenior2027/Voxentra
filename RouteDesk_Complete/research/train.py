"""Train stronger word-feature models and compare on fresh validation only."""
from pathlib import Path
import csv,json,joblib,time,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
from model_bundle import TextEnsemble
ROOT=Path(__file__).parent
def evaluate(a,b):return {'accuracy':float(accuracy_score(a,b)),'macro_f1':float(f1_score(a,b,average='macro'))}
def train(dataset=ROOT/'data/complaints.csv',output=ROOT/'models'):
    output=Path(output);output.mkdir(exist_ok=True)
    with open(dataset,encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    parts={s:[r for r in rows if r['split']==s] for s in ('train','validation','test')}
    ids=[{r['group_id'] for r in p} for p in parts.values()]
    assert all(not a&b for i,a in enumerate(ids) for b in ids[i+1:])
    old={r['group_id']:r['split'] for r in csv.DictReader((ROOT/'data/previous_groups.csv').open())}
    assert not (ids[1]|ids[2])&set(old)
    assert not ids[0]&{k for k,v in old.items() if v=='test'}
    def xy(s):return [r['complaint'] for r in parts[s]],[r['category'] for r in parts[s]]
    x,y=xy('train');vx,vy=xy('validation');tx,ty=xy('test')
    ci,ti=train_test_split(np.arange(len(vy)),test_size=.5,random_state=42,stratify=vy)
    vy=np.array(vy); y=np.array(y); ty=np.array(ty)
    print('Vectorizing',len(x),'training complaints',flush=True)
    vectorizer=TfidfVectorizer(ngram_range=(1,3),min_df=4,max_features=250000,sublinear_tf=True,dtype=np.float32)
    X=vectorizer.fit_transform(x); V=vectorizer.transform(vx)
    print('Features',X.shape,X.nnz,flush=True)
    candidates={
      'SGD logistic':SGDClassifier(loss='log_loss',alpha=1e-5,max_iter=35,tol=1e-4,random_state=42),
      'Linear SVM':LinearSVC(C=1.0,random_state=42,max_iter=2000),
    }
    calibrated={};scores={}; probs={}
    for name,model in candidates.items():
        t=time.time();print('Training',name,flush=True)
        model.fit(X,y)
        cal=CalibratedClassifierCV(FrozenEstimator(model),method='sigmoid')
        cal.fit(V[ci],vy[ci]);calibrated[name]=cal
        probs[name]=cal.predict_proba(V[ti])
        scores[name]=evaluate(vy[ti],cal.classes_[probs[name].argmax(axis=1)])
        print(name,scores[name],round(time.time()-t,1),'seconds',flush=True)
    names=list(calibrated);labels=calibrated[names[0]].classes_
    ensemble_name='Calibrated SGD + SVM ensemble'
    probs[ensemble_name]=np.mean(list(probs.values()),axis=0)
    scores[ensemble_name]=evaluate(vy[ti],labels[probs[ensemble_name].argmax(axis=1)])
    print(ensemble_name,scores[ensemble_name],flush=True)
    selected=max(scores,key=lambda n:scores[n]['macro_f1'])
    model=TextEnsemble(vectorizer,list(calibrated.values()) if selected==ensemble_name else [calibrated[selected]])
    # Select a confidence threshold on model-selection validation only. Maximize coverage while targeting 95% accuracy.
    vp=probs[selected]; confidence=vp.max(axis=1); margin=np.sort(vp,axis=1)[:,-1]-np.sort(vp,axis=1)[:,-2]
    correct=(labels[vp.argmax(axis=1)]==vy[ti]); choices=[]
    for threshold in np.arange(.45,.96,.025):
        accept=(confidence>=threshold)&(margin>=.12)
        if accept.sum()>=100 and correct[accept].mean()>=.95:choices.append((float(accept.mean()),float(threshold),float(correct[accept].mean())))
    if choices:vcov,threshold,vaccuracy=max(choices)
    else:
        threshold=.45;accept=(confidence>=threshold)&(margin>=.12);vcov=float(accept.mean());vaccuracy=float(correct[accept].mean())
    threshold=round(threshold,3)
    print('Selected',selected,'routing threshold',threshold,'validation coverage',vcov,flush=True)
    # Evaluate once on fresh test. Prior model is measured on same test for comparison.
    tp=model.predict_proba(tx); pred=labels[tp.argmax(axis=1)]
    previous=joblib.load(output/'previous_classifier.joblib')
    prior=evaluate(ty,previous.predict(tx))
    pmax=tp.max(axis=1);ordered=np.sort(tp,axis=1);accept=(pmax>=threshold)&((ordered[:,-1]-ordered[:,-2])>=.12)
    routing={'threshold':threshold,'margin_threshold':.12,'test_rows':len(ty),'automatically_routed':int(accept.sum()),'manual_review':int((~accept).sum()),'coverage':float(accept.mean()),'accuracy_among_auto_routed':float((pred[accept]==ty[accept]).mean()) if accept.any() else None,'all_test_accuracy':float((pred==ty).mean()),'validation_target':.95,'validation_coverage':vcov,'validation_accuracy_among_auto_routed':vaccuracy}
    report={'dataset':'CFPB 2019 financial complaints; balanced five-product subset','selected_model':selected,'validation_comparison':scores,'previous_model_on_same_fresh_test':prior,'train_rows':len(x),'validation_rows':len(vx),'calibration_rows':len(ci),'model_selection_rows':len(ti),'test_rows':len(tx),'train_groups':len(ids[0]),'test_groups':len(ids[2]),**evaluate(ty,pred),'classification_report':classification_report(ty,pred,output_dict=True,zero_division=0),'labels':list(labels),'confusion_matrix':confusion_matrix(ty,pred,labels=labels).tolist()}
    joblib.dump(model,output/'classifier.joblib',compress=3);(output/'metrics.json').write_text(json.dumps(report,indent=2));(output/'routing_metrics.json').write_text(json.dumps(routing,indent=2))
    print(json.dumps(report,indent=2),flush=True);print(json.dumps(routing,indent=2),flush=True)
if __name__=='__main__':train()
