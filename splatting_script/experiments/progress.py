"""Live progress for train_surface workflows (read-only: watches files the workers already write).

Each worker appends one JSON row per optimizer update to <run>/trajectory.jsonl (flushed every
128 updates). The parent polls that file while the worker runs:

* interactive terminal: a tqdm bar per job, e.g.
      hybrid_train   63%|██████▎   | 3150/5000 [01:12<00:41, 43.5 step/s, loss=0.00121]
* redirected output (logs, srun): one plain line per 10% and at the end, no carriage returns.

Verification jobs (no updates) show elapsed time while their checks run. Nothing here changes
what the workers compute.
"""
import json
import subprocess
import sys
import time
from pathlib import Path


def _iterations(command):
    if '--iterations' in command:
        return int(command[command.index('--iterations')+1])
    return None


def _trajectory(path, offset):
    """New complete rows since offset -> (rows, new offset)."""
    if not path.is_file():
        return [], offset
    with path.open('rb') as stream:
        stream.seek(offset)
        chunk = stream.read()
    end = chunk.rfind(b'\n')
    if end < 0:
        return [], offset
    rows = []
    for line in chunk[:end].splitlines():
        try: rows.append(json.loads(line))
        except ValueError: pass
    return rows, offset+end+1


def run_job(job, log, *, poll_seconds=0.5, stream=None):
    """Run one worker command with a live bar; returns the CompletedProcess-like returncode."""
    stream = stream or sys.stderr
    interactive = stream.isatty()
    total = _iterations(job['command']) if job['role'] == 'training' else None
    trajectory = Path(job['run'])/'trajectory.jsonl'
    process = subprocess.Popen(job['command'], cwd=job.get('cwd'), stdout=log, stderr=subprocess.STDOUT)
    start, offset, done, loss, next_report = time.perf_counter(), 0, 0, None, 0.1
    bar = None
    if interactive:
        from tqdm import tqdm
        bar = tqdm(total=total, desc=job['id'].ljust(14), unit='step', file=stream, dynamic_ncols=True,
                   bar_format=None if total else '{desc} {elapsed} {postfix}')
        if not total: bar.set_postfix_str('checks running')
    while True:
        returncode = process.poll()
        rows, offset = _trajectory(trajectory, offset)
        if rows:
            done += len(rows); loss = rows[-1].get('loss', loss)
            if bar is not None:
                bar.update(len(rows)); bar.set_postfix(loss='%.4g' % loss if loss is not None else '-')
            elif total and done/total >= next_report:
                elapsed = time.perf_counter()-start
                print('  %s %3d%% %d/%d updates, %.0f s elapsed, loss %.4g' % (job['id'], 100*done//total, done, total,
                      elapsed, loss), file=stream, flush=True)
                while done/total >= next_report: next_report += 0.1
        elif bar is not None and not total:
            bar.refresh()
        if returncode is not None:
            break
        time.sleep(poll_seconds)
    if bar is not None:
        bar.set_postfix_str(('done' if returncode == 0 else 'FAILED')+(', loss %.4g' % loss if loss is not None else ''))
        bar.close()
    return returncode


def summary_lines(workflow):
    """Compact end-of-run table from the training workers' result.json files."""
    results = {}
    for job in workflow['jobs']:
        path = Path(job['run'])/'result.json'
        if job['role'] == 'training' and job.get('status') == 'complete' and path.is_file():
            results[job['backend']] = json.loads(path.read_text())
            trajectory = Path(job['run'])/'trajectory.jsonl'
            if trajectory.is_file():
                rows = [line for line in trajectory.read_text().splitlines() if line.strip()]
                if rows:
                    results[job['backend']]['_final_kernels'] = json.loads(rows[-1]).get('kernel_count_after')
    if not results:
        return []
    label = {'native': 'Original HKTex', 'hybrid': 'HKS'}
    rows = [('Training interval (s)', lambda r: '%.1f' % r['training_interval_seconds']),
            ('Held-out PSNR (dB)', lambda r: '%.2f' % r['heldout_surface_quality']['trained_backend']['psnr_db']),
            ('Peak allocated (GB)', lambda r: '%.2f' % (r['memory']['allocated_bytes']/1e9)),
            ('Final kernels', lambda r: '%d' % r['_final_kernels'])]
    relight = next((r.get('relighting_evaluation') for r in results.values() if r.get('relighting_evaluation')), None)
    if relight:
        for preset in relight.get('heldout_presets', {}):
            rows.append(('Relit %s (dB)' % preset, lambda r, p=preset: '%.2f' % r['relighting_evaluation']['heldout_presets'][p]['srgb_psnr_db']))
        if relight.get('albedo'):
            rows.append(('Albedo (dB)', lambda r: '%.2f' % r['relighting_evaluation']['albedo']['srgb_psnr_db']))
    backends = [b for b in ('native', 'hybrid') if b in results]
    width = max(len(name) for name, _ in rows)
    lines = ['', 'Summary'.ljust(width)+''.join('%16s' % label[b] for b in backends)]
    if workflow.get('kernel_budget'):
        lines.insert(1, 'Kernel budget: %s' % ('author (main experiment)' if workflow['kernel_budget'] == 'author'
                                               else 'fixed (controlled comparison)'))
    for name, fn in rows:
        cells = []
        for b in backends:
            try: cells.append('%16s' % fn(results[b]))
            except (KeyError, TypeError): cells.append('%16s' % 'N/A')
        lines.append(name.ljust(width)+''.join(cells))
    if len(backends) == 2:
        try:
            speedup = results['native']['training_interval_seconds']/results['hybrid']['training_interval_seconds']
            lines.append('HKS training speedup: %.2fx' % speedup)
        except (KeyError, ZeroDivisionError):
            pass
    return lines
