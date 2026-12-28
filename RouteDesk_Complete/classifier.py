from pathlib import Path
import re,os,joblib,json
from prepare_data import normalize
ROOT=Path(__file__).parent
DEPARTMENTS={'Retail Banking':'Retail Banking Operations','Credit & Collections':'Credit & Collections Operations','Mortgage':'Mortgage Servicing'}
class Classifier:
    def __init__(self):
        self.backend=os.getenv('MODEL_BACKEND','baseline')
        self.threshold=.45
        self.margin_threshold=.12
        if self.backend!='baseline': raise ValueError('This three-department version uses the included grouped model.')
        self.model=joblib.load(ROOT/'models/classifier.joblib')
        policy=ROOT/'models/routing_metrics.json'
        if policy.exists():
            config=json.loads(policy.read_text())
            self.threshold=config['threshold']
            self.margin_threshold=config['margin_threshold']
    def predict(self,text):
        scores=dict(zip(self.model.classes_,map(float,self.model.predict_proba([normalize(text)])[0])))
        ranked=sorted(scores.items(),key=lambda kv:kv[1],reverse=True)
        category,confidence=ranked[0]
        t=text.lower()
        # Deterministic rules, not learned priority/sentiment models.
        high=bool(re.search(r'\b(urgent|emergency|hacked|fraud|fraudulent|identity theft|foreclosure|stolen|unsafe|dangerous|breach|leaked|unauthorized|overcharged|charged twice|duplicate debit|data exposed)\b',t))
        low=bool(re.search(r'\b(suggestion|minor|feedback|no rush|not urgent)\b',t))
        priority='High' if high else ('Low' if low else 'Medium')
        negative=bool(re.search(r"\b(angry|furious|terrible|awful|unacceptable|rude|frustrated|upset|hate|disappointed|broken|failed|not working|charged twice|hacked|fraud|fraudulent|missing|late|lost|wrong|not arrived|no response|spoiled)\b",t))
        positive=bool(re.search(r'\b(thank you|thanks|excellent|happy|great|appreciate)\b',t))
        sentiment='Negative' if negative else ('Positive' if positive else 'Neutral')
        review=confidence<self.threshold or (len(ranked)>1 and confidence-ranked[1][1]<self.margin_threshold) or not re.search('[a-zA-Z]{3}',text) or len(re.findall(r'\b[a-zA-Z]{2,}\b',text))<4
        return {'category':category,'confidence':round(confidence,4),'priority':priority,'sentiment':sentiment,'department':'Manual Review' if review else DEPARTMENTS[category],'needs_review':review,'model':self.backend}
