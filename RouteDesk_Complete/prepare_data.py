import re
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
