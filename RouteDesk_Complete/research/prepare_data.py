"""Prepare a balanced, deduplicated sample from the uploaded CFPB 2019 snapshot."""
from pathlib import Path
import argparse,zipfile,collections,hashlib,re,csv,json,random
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).parent
MAPPING={
'Mortgage':'Mortgage','Debt collection':'Debt Collection',
'Credit reporting':'Credit Reporting','Credit reporting, credit repair services, or other personal consumer reports':'Credit Reporting',
'Credit card':'Card Services','Credit card or prepaid card':'Card Services','Prepaid card':'Card Services',
'Bank account or service':'Bank Accounts','Checking or savings account':'Bank Accounts'}
TEXT='Consumer complaint narrative'
def normalize(text):
    # CFPB already redacts many identifiers. Remove additional obvious identifiers before use.
    text=str(text).lower()
    text=re.sub(r'\b[\w.+-]+@[\w.-]+\.\w+\b',' [email] ',text)
    text=re.sub(r'https?://\S+|www\.\S+',' [url] ',text)
    text=re.sub(r'\b\d[\d .()/-]{6,}\d\b',' [number] ',text)
    text=re.sub(r'\b\d+\b',' [num] ',text)
    text=re.sub(r'\b[x*]{2,}\b',' [redacted] ',text)
    return re.sub(r'\s+',' ',text).strip()
def prepare(source,per_class=20000):
    source=Path(source); groups={}; conflicting=set(); counts=collections.Counter(); narrative_counts=collections.Counter(); total=0
    def read_csv(stream):
        nonlocal total
        for d in pd.read_csv(stream,usecols=['Product',TEXT],dtype=str,chunksize=50000):
            total+=len(d); counts.update(d.Product.value_counts().to_dict()); narrative_counts.update(d[d[TEXT].notna()].Product.value_counts().to_dict())
            for product,txt in d.dropna(subset=[TEXT])[['Product',TEXT]].itertuples(index=False,name=None):
                label=MAPPING.get(product)
                if not label:continue
                clean=normalize(txt)
                if len(clean.split())<12: continue
                h=hashlib.sha256(clean.encode('utf-8')).hexdigest()
                if h in conflicting:continue
                if h in groups:
                    if groups[h][0]!=label:
                        conflicting.add(h); del groups[h]
                else:groups[h]=(label,clean)
    if source.suffix=='.zip':
        with zipfile.ZipFile(source) as z:
            n=next(n for n in z.namelist() if n.endswith('.csv'))
            with z.open(n) as f:read_csv(f)
    else:
        with source.open('rb') as f:read_csv(f)
    rng=random.Random(42); buckets=collections.defaultdict(list)
    for h,(label,text) in groups.items():buckets[label].append((text,label,h))
    previous={r['group_id']:r['split'] for r in csv.DictReader((ROOT/'data/previous_groups.csv').open())}
    n=min(per_class,min(map(len,buckets.values())))
    rows=[]
    for label in sorted(buckets):
        fresh=[a for a in buckets[label] if a[2] not in previous]
        held=rng.sample(fresh,2000)
        hold_ids={a[2] for a in held}
        train_pool=[a for a in buckets[label] if a[2] not in hold_ids and previous.get(a[2])!='test']
        train=rng.sample(train_pool,n-2000)
        for split,records in [('train',train),('validation',held[:1000]),('test',held[1000:])]:
            rows.extend((*item,split) for item in records)
    rng.shuffle(rows)
    path=ROOT/'data/complaints.csv';path.parent.mkdir(exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f: w=csv.writer(f);w.writerow(['complaint','category','group_id','split']);w.writerows(rows)
    metadata={'source':'CFPB Consumer Complaint Database, rows.csv (2019 snapshot provided by user)','total_source_rows':total,'source_rows_with_narrative':sum(narrative_counts.values()),'mapping':MAPPING,'source_product_counts':dict(counts),'eligible_unique_by_category':{k:len(v) for k,v in buckets.items()},'conflicting_duplicate_texts_removed':len(conflicting),'per_category':n,'selected_rows':len(rows),'seed':42,'split':'90,000 train / 5,000 validation / 5,000 fresh test; fresh validation/test exclude ALL previous 50,000 groups; previous test excluded from training; exact normalized deduplication'}
    (path.parent/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--per-class',type=int,default=20000);a=p.parse_args();prepare(a.source,a.per_class)
