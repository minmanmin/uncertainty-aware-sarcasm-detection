"""Synthetic sanity test only; not MUStARD and not project results."""
import json,tempfile,subprocess,sys
from pathlib import Path
with tempfile.TemporaryDirectory() as td:
    d=Path(td); records={}
    for i in range(100):
        y=(i//10+i)%2
        records[str(i)]={'utterance':'wonderful waiting again' if y else 'normal bus arrived','context':['the bus was late' if y else 'we arrived safely'],'speaker':f'speaker{i%10}','show':f'show{(i//10)%4}','sarcasm':bool(y)}
    data=d/'synthetic.json'; data.write_text(json.dumps(records))
    for protocol in ['random','speaker','show']:
        out=d/protocol
        subprocess.run([sys.executable,str(Path(__file__).with_name('experiment.py')),'--data',str(data),'--protocol',protocol,'--calibrate','--out',str(out)],check=True)
        assert (out/'metrics.json').exists()
        subprocess.run([sys.executable,str(Path(__file__).with_name('plot_results.py')),str(out)],check=True)
    print('Synthetic smoke test passed (TF-IDF only); no real benchmark tested.')
