from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
from audit import expected,art
def pack(name,paths):
    with ZipFile(name,'w',ZIP_DEFLATED,compresslevel=5) as z:
        for p in paths:
            z.write(p, "README.md" if str(p) == "ONLINE_TAGS.md" else p)
    with ZipFile(name) as z:
        assert z.testzip() is None
        print(name,len(z.namelist()),Path(name).stat().st_size)
if __name__=='__main__':
    assert set(json.loads((art/'replay.json').read_text()))==expected()
    guide = 'ONLINE_TAGS.md' if Path('ONLINE_TAGS.md').exists() else 'README.md'
    sources=[guide] + 'run_all.sh finish.sh setup.sh requirements.txt trial_tags.py window.py test_window.py rear.py walk.py gate.py recovery.py depth.py covariance.py test_fixed.py audit.py report.py snapshots.py maps.py path_view.py verify_report.js bundle.py'.split()
    pack('Go2-online-fixed.zip',sources+sorted(Path('compat').glob('*'))+sorted(Path('results_fixed').glob('*')))
    pack('Go2-runs-fixed.zip',[Path('runs_fixed')/(stem+ext) for stem in sorted(expected()) for ext in ('.json','.npz')])
