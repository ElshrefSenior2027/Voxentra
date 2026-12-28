import os,tempfile,unittest
from pathlib import Path
tmp=tempfile.TemporaryDirectory()
os.environ['COMPLAINT_DB']=str(Path(tmp.name)/'test.sqlite')
os.environ['ADMIN_TOKEN']='test-secret'
from fastapi.testclient import TestClient
from app import app
from classifier import DEPARTMENTS
class TestSystem(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        self.auth={'X-Admin-Token':'test-secret'}
    def test_end_to_end(self):
        response=self.client.post('/api/tickets',json={'complaint':'My credit card statement includes a fraudulent charge that I disputed.'})
        self.assertEqual(response.status_code,201,response.text)
        t=response.json()
        self.assertEqual(t['category'],'Retail Banking')
        self.assertIn(t['department'],[DEPARTMENTS[t['category']],'Manual Review'])
        i=t['id']
        self.assertEqual(self.client.get('/api/staff/tickets').status_code,401)
        self.assertEqual(self.client.get('/api/tickets/'+i).json()['status'],'New')
        self.assertNotIn('complaint',self.client.get('/api/tickets/'+i).json())
        self.assertEqual(self.client.patch('/api/staff/tickets/'+i,headers=self.auth,json={'status':'Resolved','department':'Retail Banking Operations','priority':'High'}).status_code,200)
        self.assertEqual(self.client.get('/api/tickets/'+i).json()['status'],'Resolved')
        self.assertTrue(any(x['id']==i for x in self.client.get('/api/staff/tickets',headers=self.auth).json()))
    def test_validation(self):
        self.assertEqual(self.client.post('/api/tickets',json={'complaint':'hi'}).status_code,422)
        self.assertEqual(self.client.get('/api/tickets/RD-UNKNOWN').status_code,404)
    def test_manual_review(self):
        d=self.client.post('/api/predict',json={'complaint':'zzzzzz zzzzzz zzzzzz'}).json()
        self.assertTrue(d['needs_review'])
        self.assertEqual(d['department'],'Manual Review')
    def test_pages_and_metrics(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/static/app.js').status_code,200)
        overview=self.client.get('/api/project').json()
        self.assertEqual(overview['test_rows'],4500)
        self.assertAlmostEqual(overview['accuracy'],.9382222222222222)
        self.assertEqual(self.client.get('/api/staff/metrics',headers=self.auth).json()['test_groups'],4500)
if __name__=='__main__':unittest.main()
