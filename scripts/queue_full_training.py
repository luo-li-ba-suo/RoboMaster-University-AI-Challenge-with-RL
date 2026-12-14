"""Wait for the preceding LSTM experiment, then launch a fixed-source no-LSTM run."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]


def write_json(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predecessor-status',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    options=parser.parse_args()
    out=options.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'queue.json').exists() or (out/'manifest.json').exists():
        raise FileExistsError('An existing queued/run experiment is being preserved')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True):
        raise RuntimeError('Queue requires committed clean source')
    command=[str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/run_full_training.py'),
             '--no-lstm','--output-dir',str(out)]
    queue={'source_commit':commit,'architecture':'feedforward','queue_pid':os.getpid(),
           'target_steps':100000000,'predecessor_status':str(options.predecessor_status),
           'command':command,'created_at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()}
    write_json(out/'queue.json',queue)
    try:
        while True:
            predecessor=json.loads(options.predecessor_status.read_text())
            if predecessor['state']=='completed':
                break
            state='blocked_predecessor' if predecessor['state'] in ('failed','stopped') else 'queued'
            progress=predecessor.get('progress',{})
            write_json(out/'status.json',{'state':state,'source_commit':commit,'architecture':'feedforward',
                       'target_steps':100000000,'checked_at':time.time(),
                       'predecessor_state':predecessor['state'],
                       'predecessor_steps':progress.get('total_steps'),
                       'predecessor_target_steps':predecessor.get('target_steps'),
                       'predecessor_remaining_seconds_estimate':predecessor.get('remaining_seconds_estimate')})
            time.sleep(30)
        current = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        if current != commit:
            raise RuntimeError('Queued source commit changed; refusing to run a different experiment')
        environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                         PYTHONPATH=f'{ROOT/"robomaster2D"}:{ROOT}',MPLBACKEND='Agg')
        with (out/'supervisor.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                           stdout=log,stderr=subprocess.STDOUT,check=True,start_new_session=True)
    except BaseException as exc:
        (out/'queue-failure.txt').write_text(traceback.format_exc())
        if not (out/'manifest.json').exists():
            write_json(out/'status.json',{'state':'queue_failed','error':str(exc),'source_commit':commit})
        raise


if __name__=='__main__':
    main()
