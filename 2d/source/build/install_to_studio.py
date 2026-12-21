# pack/ 의 캐릭터를 Studio 저장소 안에 내장 캐릭터로 설치한다 (경로만 바꿔 복사)
import json, os, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ID = 'mychar'
SRC = os.path.join(ROOT, 'pack', 'characters', ID)
REPO = os.path.join(ROOT, 'studio', 'repo')
pub = os.path.join(REPO, 'public', 'characters', ID)
if os.path.isdir(pub):
    shutil.rmtree(pub)
shutil.copytree(SRC, pub)
os.remove(os.path.join(pub, 'pack.json'))
rig = json.load(open(os.path.join(SRC, 'rig.json')))
for p in rig['parts']:
    p['src'] = p['src'].replace('./parts/', f'./characters/{ID}/parts/')
json.dump(rig, open(os.path.join(pub, 'rig.json'), 'w'), ensure_ascii=False, indent=1)
pack = json.load(open(os.path.join(SRC, 'pack.json')))
pack['assetBase'] = f'./characters/{ID}'
os.makedirs(os.path.join(REPO, 'src', 'characters', ID), exist_ok=True)
json.dump(pack, open(os.path.join(REPO, 'src', 'characters', ID, 'pack.json'), 'w'), ensure_ascii=False, indent=2)
print('installed', len(rig['parts']), 'parts ->', pub)
