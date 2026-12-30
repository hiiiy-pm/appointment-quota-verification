"""Only retrieve the two public annual files from the cited Zenodo record."""
from pathlib import Path
import json,shutil,urllib.request,urllib.parse,zipfile,re,hashlib
def fetch(target):
    api='https://zenodo.org/api/records/17239943'
    with urllib.request.urlopen(api,timeout=45) as response:
        files=json.load(response)['files']
    expected=json.loads(Path(__file__).with_name('hashes.json').read_text())
    for year,checksum in expected.items():
        candidates=[x['key'] for x in files if re.fullmatch('dataset_'+year+r'_hash\.(csv|zip)',x['key'],re.I)]
        if not candidates: raise ValueError('Please use manual download')
        name=sorted(candidates)[0]; dest=target/name
        if dest.exists(): continue
        temp=dest.with_suffix('.part')
        print('Downloading',name,flush=True)
        with urllib.request.urlopen(api+'/files/'+urllib.parse.quote(name)+'/content',timeout=120) as response,temp.open('wb') as out:
            shutil.copyfileobj(response,out)
        if name.lower().endswith('.zip'):
            with zipfile.ZipFile(temp) as z:
                members=[m for m in z.namelist() if m.lower().endswith('.csv') and '__MACOSX' not in m]
                if len(members)!=1:raise ValueError('Please use manual download')
                raw=z.read(members[0])
        else:raw=temp.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=checksum:raise ValueError('Annual CSV version mismatch')
        temp.replace(dest)
