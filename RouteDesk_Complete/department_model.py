import numpy as np
MAPPING={'Bank Accounts':'Retail Banking','Card Services':'Retail Banking','Credit Reporting':'Credit & Collections','Debt Collection':'Credit & Collections','Mortgage':'Mortgage'}
class DepartmentModel:
    """Aggregate the original five-class calibrated probabilities into three operational departments."""
    def __init__(self,fine):
        self.fine=fine
        self.classes_=np.array(sorted(set(MAPPING.values())))
        self.index=np.array([list(self.classes_).index(MAPPING[c]) for c in fine.classes_])
    def predict_proba(self,text):
        p=self.fine.predict_proba(text)
        out=np.zeros((len(p),len(self.classes_)))
        for i,j in enumerate(self.index):out[:,j]+=p[:,i]
        return out
    def predict(self,text):
        return self.classes_[self.predict_proba(text).argmax(axis=1)]
