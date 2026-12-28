"""Serializable vectorizer + calibrated classifier(s)."""
import numpy as np
class TextEnsemble:
    def __init__(self,vectorizer,models):
        self.vectorizer=vectorizer
        self.models=models
        self.classes_=models[0].classes_
        assert all(np.array_equal(m.classes_,self.classes_) for m in models)
    def predict_proba(self,text):
        x=self.vectorizer.transform(text)
        return np.mean([m.predict_proba(x) for m in self.models],axis=0)
    def predict(self,text):
        return self.classes_[np.argmax(self.predict_proba(text),axis=1)]
