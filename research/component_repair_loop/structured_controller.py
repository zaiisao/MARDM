"""Resume the bounded structured-output repair sequence and enforce its gates."""
from common import *
from continuation_pipeline import process_running
import argparse
import subprocess
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--resume', action='store_true')
    p.add_argument('--budget-hours', type=float, default=8)
    p.add_argument('--reserve-seconds', type=int, default=120)
    p.add_argument('--visible-gpu', default='1')
    p.add_argument('--status', action='store_true')
    a = p.parse_args()
    statefile = HERE/'structured_controller_state.json'
    state = read(statefile) if a.resume and statefile.exists() else {}
    start = read(HERE/'pipeline_state.json')['started']
    deadline = start + a.budget_hours*3600
    state.update(started=start, deadline=deadline, stages=state.get('stages', {}))

    def save():
        state['updated'] = time.time()
        state['remaining_seconds'] = max(0, int(deadline-time.time()))
        dump(statefile, state)

    def run(name, script, args, marker, gated=False):
        path = HERE/'results'/marker
        if path.exists():
            result = 'pass' if not gated or read(path)['gate_pass'] else 'fail'
            state['stages'][name] = dict(status=result, reused=True, marker=str(path.relative_to(HERE)))
            save()
            return result
        target = HERE/script
        if a.status:
            return 'pending'
        while process_running(target, args):
            if time.time() >= deadline-a.reserve_seconds:
                state['stages'][name] = dict(status='external_running_budget_limit')
                save()
                return 'blocked'
            state['stages'][name] = dict(status='running_external')
            save()
            time.sleep(5)
            if path.exists():
                return run(name, script, args, marker, gated)
        left = deadline-time.time()-a.reserve_seconds
        if left <= 0:
            state['stages'][name] = dict(status='budget_blocked')
            save()
            return 'blocked'
        env = dict(os.environ, PYTHONPATH=str(ROOT), REPAIR_DEVICE='cuda:0',
                   CUDA_VISIBLE_DEVICES=a.visible_gpu, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        subprocess.run(['nvidia-smi','-L'],check=True,stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable,'-c','import torch; assert torch.cuda.is_available()'],
                       env=env,check=True)
        log = STORE/f'controller_{name}.log'
        state['stages'][name] = dict(status='running',command=[script,*args],log=str(log))
        save()
        cmd = ['sh',str(target),*args] if script.endswith('.sh') else [sys.executable,'-u',str(target),*args]
        try:
            with log.open('a') as f:
                proc = subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=left)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -1
        status = ('pass' if not gated or read(path)['gate_pass'] else 'fail') if code == 0 and path.exists() else 'failed'
        state['stages'][name].update(status=status, exit_code=code)
        save()
        return status

    for candidate in ('posterior','speed','clearance','margin','nonlinear'):
        prefix = 'structured_'+candidate
        fit = run(prefix+'_fit',prefix+'_fit.py',[],prefix+'_fit.json')
        if fit != 'pass':
            continue
        dev = run(prefix+'_development',prefix+'_native.py',['development'],
                  prefix+'_native_development.json',True)
        if dev != 'pass':
            continue
        confirmation = run(prefix+'_confirmation_S',('run_structured_parallel.sh' if candidate=='posterior' else 'run_structured_'+candidate+'_parallel.sh'),['confirmation_S'],
                           prefix+'_native_confirmation_S.json',True)
        if confirmation != 'pass':
            continue
        run(prefix+'_prior_R',('run_structured_parallel.sh' if candidate=='posterior' else 'run_structured_'+candidate+'_parallel.sh'),['prior_R'],prefix+'_native_prior_R.json',True)
    state['status'] = 'screened_or_blocked'
    save()
    print(json.dumps(state,indent=2))


if __name__ == '__main__':
    main()
