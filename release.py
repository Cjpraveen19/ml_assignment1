"""Export only reviewed files. Register a URL only on a byte-for-byte match."""
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlparse
import json,sys,zipfile
root=Path(__file__).resolve().parents[2]
def pack(pilot=False):
    mode='pilot' if pilot else 'warehouse'
    metrics=root/f'work/outputs/{mode}-metrics.json'
    paper=root/('work/preview/index.html' if pilot else 'docs/index.html')
    assert json.loads(metrics.read_text())['mode']==mode
    assert ('Starter study' if pilot else 'Warehouse study') in paper.read_text()
    books=sorted((root/'work/notebooks').glob('*.ipynb'))
    assert len(books)==10
    for p in books:
        cells=[c for c in json.loads(p.read_text())['cells'] if c['cell_type']=='code']
        assert cells and all(c['execution_count'] and c['outputs'] for c in cells)
        if p.name.startswith(('w05','w06','w07','capstone')):assert "mode='"+mode+"'" in p.read_text()
    assert all('hf_' not in p.read_text() or not __import__('re').search(r'hf_[A-Za-z0-9]{20,}',p.read_text()) for p in books)
    files=books+[root/'work/scripts'/n for n in ('study.py','build.py','paper.py','release.py')]+[root/'work/RUN.md',metrics,paper]
    if not pilot: files.append(root/'work/outputs/warehouse-grain.json')
    with zipfile.ZipFile(root/('FlyRank-Capstone.zip' if pilot else 'Publish.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(root))
def register(url):
    u=urlparse(url)
    assert u.scheme=='https' and u.hostname and not (u.username or u.password or u.query or u.fragment)
    page=(root/'docs/index.html').read_bytes()
    assert b'Warehouse study' in page and b'https://flyrank.ai' in page
    with urlopen(url,timeout=25) as res:
        assert res.status==200 and res.read()==page,'Published page does not match the warehouse paper.'
        live=res.geturl()
    assert live.startswith('https://') and not any(ch.isspace() for ch in live)
    (root/'submission').mkdir(exist_ok=True)
    (root/'submission/paper_url.txt').write_text(live+'\n')
    print('Verified',live)
if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    else:
        assert sys.argv[1] in ('pilot','warehouse')
        pack(sys.argv[1]=='pilot')
