from pathlib import Path
import os, sqlite3, secrets, threading, hmac
from datetime import datetime,timezone
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from classifier import Classifier,DEPARTMENTS
ROOT=Path(__file__).parent
DB=Path(os.getenv('COMPLAINT_DB',str(ROOT/'complaints_three.sqlite3')))
model=Classifier()
app=FastAPI(title="RouteDesk Complaint Classification API",version="1.0")
STATUSES=['New','In progress','Resolved']
PRIORITIES=['Low','Medium','High']
DEPTS=list(DEPARTMENTS.values())+['Manual Review']
TOKEN=os.getenv('ADMIN_TOKEN','demo-admin-2026')
def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def connect():
    c=sqlite3.connect(DB,timeout=10); c.row_factory=sqlite3.Row; return c
def init():
    with connect() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS tickets(
        id TEXT PRIMARY KEY, complaint TEXT NOT NULL, category TEXT NOT NULL,
        confidence REAL NOT NULL, department TEXT NOT NULL, priority TEXT NOT NULL,
        sentiment TEXT NOT NULL, needs_review INTEGER NOT NULL, model TEXT NOT NULL,
        status TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL)""")
init()
def staff(x_admin_token:str=Header(default='')):
    if not hmac.compare_digest(x_admin_token,TOKEN): raise HTTPException(401,'Invalid staff access code')
class Complaint(BaseModel):
    complaint:str=Field(min_length=10,max_length=2000)
class Update(BaseModel):
    status:str
    department:str
    priority:str
def clean(s):
    s=s.strip()
    if len(s)<10: raise HTTPException(422,'Enter at least 10 characters.')
    return s
def rowdata(r):
    d=dict(r); d['needs_review']=bool(d['needs_review']); return d
@app.get('/api/health')
def health(): return {'status':'ok','model':model.backend}
@app.post('/api/predict')
def predict(body:Complaint): return model.predict(clean(body.complaint))
@app.post('/api/tickets',status_code=201)
def create(body:Complaint):
    text=clean(body.complaint); p=model.predict(text); i='RD-'+secrets.token_hex(8).upper(); ts=now()
    with connect() as c:
        c.execute('INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(i,text,p['category'],p['confidence'],p['department'],p['priority'],p['sentiment'],int(p['needs_review']),p['model'],'New',ts,ts))
        r=c.execute('SELECT * FROM tickets WHERE id=?',(i,)).fetchone()
    return rowdata(r)
@app.get('/api/tickets/{ticket_id}')
def track(ticket_id:str):
    with connect() as c:
        r=c.execute('SELECT id,category,department,priority,status,created,updated FROM tickets WHERE id=?',(ticket_id.strip().upper(),)).fetchone()
    if not r: raise HTTPException(404,'Ticket not found. Check the complete tracking code.')
    return dict(r)
@app.get('/api/staff/tickets',dependencies=[Depends(staff)])
def tickets():
    with connect() as c: return [rowdata(r) for r in c.execute('SELECT * FROM tickets ORDER BY created DESC,id DESC')]
@app.patch('/api/staff/tickets/{ticket_id}',dependencies=[Depends(staff)])
def update(ticket_id:str,body:Update):
    if body.status not in STATUSES or body.department not in DEPTS or body.priority not in PRIORITIES: raise HTTPException(422,'Invalid ticket fields.')
    with connect() as c:
        r=c.execute('SELECT id FROM tickets WHERE id=?',(ticket_id,)).fetchone()
        if not r: raise HTTPException(404,'Ticket not found.')
        c.execute('UPDATE tickets SET status=?,department=?,priority=?,updated=?,needs_review=? WHERE id=?',(body.status,body.department,body.priority,now(),int(body.department=='Manual Review'),ticket_id))
        return rowdata(c.execute('SELECT * FROM tickets WHERE id=?',(ticket_id,)).fetchone())
@app.get('/api/staff/metrics',dependencies=[Depends(staff)])
def metrics():
    import json
    p=ROOT/'models'/('bert_metrics.json' if model.backend=='bert' else 'metrics.json')
    if not p.exists(): return {'dataset':'Metrics unavailable for selected model'}
    report=json.loads(p.read_text(encoding='utf-8'))
    routing=ROOT/'models/routing_metrics.json'
    if model.backend=='baseline' and routing.exists(): report['routing']=json.loads(routing.read_text(encoding='utf-8'))
    return report
@app.get('/api/project')
def project_overview():
    import json
    report=json.loads((ROOT/'models/metrics.json').read_text(encoding='utf-8'))
    routing=json.loads((ROOT/'models/routing_metrics.json').read_text(encoding='utf-8'))
    return {'title':'Customer Complaint Classification and Intelligent Routing System',
            'model':report['selected_model'],'accuracy':report['accuracy'],'macro_f1':report['macro_f1'],
            'train_rows':report['train_rows'],'validation_rows':report['validation_rows'],'test_rows':report['test_rows'],
            'labels':report['labels'],'classification_report':{k:report['classification_report'][k] for k in report['labels']},
            'routing':routing,'departments':DEPARTMENTS}
@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
