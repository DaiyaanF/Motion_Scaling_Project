#!/usr/bin/env python3
"""Study launcher: runs the 12 measured runs for one participant, in order.
Runs 1-9 are the main study; runs 10-12 belong to a separate study and are
collected in the same session.

    Fixed scale (one path, seed 108)
      1  fixed_1.0        1.0x for all 20 segments
      2  fixed_0.5        0.5x
      3  fixed_2.0        2.0x
    Step: the scale jumps at each segment boundary (one path, seed 128)
      4  step_staircase   0.5 -> 2.5 -> 0.5 ... in 0.5 steps, one step per segment
      5  step_random_d1   fixed pseudo-random order, each change at most 1.0
      6  step_random_d2   fixed pseudo-random order, each change at most 2.0
    Quadratic: same three schedules, but the scale eases smoothly from one
    segment's value to the next across each segment (one path, seed 107)
      7  quad_staircase
      8  quad_random_d1
      9  quad_random_d2
    Scale shown on screen (separate study): quadratic as above, with the
    current scale (e.g. "1.5x") displayed at the top of the view (one path, seed 148)
     10  shown_quad_staircase   same staircase as runs 4 and 7
     11  shown_quad_random_d1   its own random order, each change at most 1.0
     12  shown_quad_random_d2   its own random order, each change at most 2.0

Every run is 20 segments. Paths and schedules are the same for every
participant; the schedules are written out below so they are known in advance.

Usage (from Motion_Scaling_Project/src, with dVRK, AMBF and the teleop running):
    python run_study.py P01                  # all 12 runs
    python run_study.py P01 --set main       # runs 1-9 only
    python run_study.py P01 --set shown      # runs 10-12 only
    python run_study.py P01 --start-at 5     # resume from run 5
    python run_study.py P01 --only 3         # just run 3 (e.g. to redo it)
    python run_study.py P01 --arm left       # participant uses the left hand (MTML/PSM1)
    python run_study.py --plan               # print the schedules and exit
    python run_study.py P01 -- --no-incision # anything after -- goes to every run

Practice is separate and not part of the analysis, e.g.:
    python bezier_collector.py --participant P01 --trial-label practice --segments 4 --fixed 1.0
"""
import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SEGMENTS = 20
DATA_ROOT = Path(os.path.expanduser('~/intel_motion_scaling/bezier_data'))

# One path per condition, the same for every participant. Chosen for nearly
# equal length (1559-1561 mm) and curvature so the conditions are comparable.
# 'shown' (runs 10-12) is generated in a box with the top 16 mm kept free for
# the scale readout; seed 148 gives 1577 mm with similar curvature.
PATH_SEED = {'fixed': 108, 'step': 128, 'quad': 107, 'shown': 148}

# Scale per segment (segment 1 first). 0.5x to 2.5x in 0.5x levels.
STAIRCASE = [0.5, 1.0, 1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5, 1.0,
             1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5, 1.0, 1.5, 2.0]
# Generated once (numpy seed 2026 / 2027, start 1.0, every change non-zero,
# each level used 3-5 times) and frozen here. Do not regenerate mid-study.
RANDOM_D1 = [1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 2.0, 1.0, 2.0, 1.5,
             0.5, 1.5, 2.5, 1.5, 0.5, 1.0, 2.0, 2.5, 1.5, 1.0]
RANDOM_D2 = [1.0, 0.5, 2.0, 1.0, 2.5, 1.0, 2.0, 2.5, 1.5, 0.5,
             1.0, 1.5, 0.5, 1.5, 0.5, 2.5, 1.0, 2.0, 0.5, 2.0]

# Runs 11-12: same rules, own orders (numpy seed 2028 / 2029, at most 6
# segments matching runs 5/8 or 6/9 at the same position).
SHOWN_RANDOM_D1 = [1.0, 0.5, 1.5, 2.0, 2.5, 1.5, 2.0, 1.5, 2.0, 2.5,
                   2.0, 2.5, 2.0, 1.5, 1.0, 0.5, 1.0, 0.5, 1.5, 2.5]
SHOWN_RANDOM_D2 = [1.0, 1.5, 0.5, 2.5, 1.0, 2.0, 0.5, 1.5, 1.0, 2.5,
                   2.0, 0.5, 2.5, 0.5, 2.0, 2.5, 0.5, 1.0, 1.5, 1.0]

SCHEDULES = {'staircase': STAIRCASE, 'random_d1': RANDOM_D1, 'random_d2': RANDOM_D2}
SHOWN_SCHEDULES = {'staircase': STAIRCASE, 'random_d1': SHOWN_RANDOM_D1, 'random_d2': SHOWN_RANDOM_D2}
MAX_DELTA = {'staircase': 0.5, 'random_d1': 1.0, 'random_d2': 2.0}
SETS = {'all': range(1, 13), 'main': range(1, 10), 'shown': range(10, 13)}


def build_runs():
    runs = []
    for scale in (1.0, 0.5, 2.0):
        runs.append({'label': f'fixed_{scale}', 'family': 'fixed',
                     'args': ['--fixed', str(scale)], 'schedule': [scale] * SEGMENTS})
    for family, flag in (('step', '--step'), ('quad', '--quadratic')):
        for name, sched in SCHEDULES.items():
            runs.append({'label': f'{family}_{name}', 'family': family,
                         'args': [flag, ','.join(str(v) for v in sched)], 'schedule': sched})
    for name, sched in SHOWN_SCHEDULES.items():
        runs.append({'label': f'shown_quad_{name}', 'family': 'shown',
                     'args': ['--quadratic', ','.join(str(v) for v in sched), '--show-scale'],
                     'schedule': sched})
    for r in runs:
        r['args'] += ['--segments', str(SEGMENTS), '--seed', str(PATH_SEED[r['family']])]
    return runs


def check_schedules():
    levels = {0.5, 1.0, 1.5, 2.0, 2.5}
    for name, s in list(SCHEDULES.items()) + list(SHOWN_SCHEDULES.items()):
        assert len(s) == SEGMENTS, f'{name}: {len(s)} values, need {SEGMENTS}'
        assert set(s) <= levels, f'{name}: value outside 0.5-2.5'
        for a, b in zip(s, s[1:]):
            assert a != b and abs(b - a) <= MAX_DELTA[name] + 1e-9, f'{name}: bad change {a} -> {b}'


def print_plan(numbered):
    print(f'{"#":>2}  {"label":<21} path  scale per segment (1-{SEGMENTS})')
    for i, r in numbered:
        print(f'{i:>2}  {r["label"]:<21} {PATH_SEED[r["family"]]:<5} ' + ' '.join(f'{v:.1f}' for v in r['schedule']))


def bag_names(pdir):
    return {b.name for b in pdir.glob('sliding_*') if b.is_dir()}


def ask(prompt, choices):
    while True:
        a = input(prompt).strip().lower()
        if a in choices:
            return a
        print(f'  Type one of: {", ".join(c if c else "Enter" for c in choices)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('participant', nargs='?')
    ap.add_argument('--set', choices=list(SETS), default='all',
                    help='all (1-12, default), main (1-9) or shown (10-12)')
    ap.add_argument('--start-at', type=int, default=1, help='first run number (1-12)')
    ap.add_argument('--only', type=int, choices=range(1, 13), metavar='N', help='run just run N (1-12)')
    ap.add_argument('--plan', action='store_true', help='print the schedules and exit')
    ap.add_argument('--no-ring', action='store_true', help='hide the detection ring around the tip')
    ap.add_argument('--arm', choices=['right', 'left'], default='right',
                    help='hand the participant uses: right = MTMR/PSM2 (default), left = MTML/PSM1')
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        i = argv.index('--'); extra = argv[i + 1:]; argv = argv[:i]
    a = ap.parse_args(argv)

    check_schedules()
    runs = build_runs()
    if a.plan:
        print_plan(list(enumerate(runs, 1))); return
    if not a.participant:
        ap.error('give a participant ID, e.g. P01')
    numbered = list(enumerate(runs, 1))
    if a.only:
        numbered = [numbered[a.only - 1]]
    else:
        numbered = [(n, r) for n, r in numbered if n in SETS[a.set] and n >= a.start_at]

    here = Path(__file__).resolve().parent
    pdir = DATA_ROOT / a.participant
    pdir.mkdir(parents=True, exist_ok=True)
    log_path = pdir / 'study_log.csv'
    new_log = not log_path.exists()
    header = ['run', 'label', 'bag', 'started', 'finished', 'exit_code', 'operator_note', 'arm']
    if not new_log:
        # Logs written before the arm option: add the column to their header
        lines = log_path.read_text().splitlines(keepends=True)
        if lines and lines[0].strip() == ','.join(header[:-1]):
            lines[0] = ','.join(header) + '\n'
            log_path.write_text(''.join(lines))
        used = {row.get('arm') for row in csv.DictReader(open(log_path))} - {None, ''}
        if used and used != {a.arm}:
            print(f'Note: earlier runs for {a.participant} used the {"/".join(sorted(used))} arm; '
                  f'this session uses the {a.arm} arm.')
    common = (['--participant', a.participant, '--arm', a.arm]
              + ([] if a.no_ring else ['--show-detection']) + extra)

    print(f'Participant {a.participant} ({a.arm} arm): {len(numbered)} run(s). Log: {log_path}\n')
    print_plan(numbered)
    with open(log_path, 'a', newline='') as fh:
        log = csv.writer(fh)
        if new_log:
            log.writerow(header)
        idx = 0
        while idx < len(numbered):
            n, r = numbered[idx]
            print(f'\n=== Run {n}/12: {r["label"]} ===')
            print('Scale per segment: ' + ' '.join(f'{v:.1f}' for v in r['schedule']))
            go = ask('Press Enter to start, s to skip, q to quit: ', ('', 's', 'q'))
            if go == 'q':
                break
            if go == 's':
                idx += 1; continue
            before = bag_names(pdir); started = datetime.now().isoformat(timespec='seconds')
            cmd = [sys.executable, str(here / 'bezier_collector.py'), '--trial-label', r['label']] + r['args'] + common
            try:
                code = subprocess.call(cmd, cwd=here)
            except KeyboardInterrupt:
                code = 'interrupted'
            bag = ' '.join(sorted(bag_names(pdir) - before))
            print(f'\nRun {n} ended (exit {code}), saved as {bag or "?"}')
            nxt = ask('Enter = keep and continue, r = redo this run, q = quit: ', ('', 'r', 'q'))
            note = {'': 'kept', 'r': 'redo', 'q': 'kept'}[nxt]
            log.writerow([n, r['label'], bag, started, datetime.now().isoformat(timespec='seconds'), code, note, a.arm])
            fh.flush()
            if nxt == 'q':
                break
            if nxt == '':
                idx += 1
    print(f'\nDone. Runs marked "redo" in {log_path} should be left out of the analysis.')


if __name__ == '__main__':
    main()
