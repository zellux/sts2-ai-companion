"""Pin diagnostic inputs before F8 or F9 checkpoint rotation and launch isolated probes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('target/terminal_10m_f8')
OUT = Path('target/f8_eval/ppo')


def capture(state, start=100):
    n = len(state['batches'])
    if n >= start+9 and n % 10 in (9, 0):
        dest = OUT/f'{n}.pt'
        boundary = n if n % 10 == 0 else n + 1
        if not dest.exists() and not (OUT/f'{boundary}.json').exists():
            os.link(state['path'], dest)


def main(start, end):
    OUT.mkdir(parents=True, exist_ok=True)
    child = None
    while True:
        state = json.loads((ROOT/'state.json').read_text())
        n = len(state['batches'])
        capture(state, start)
        if child and child.poll() is not None:
            if child.returncode:
                raise RuntimeError(f'probe failed with status {child.returncode}')
            child = None
        due = n // 10 * 10
        if child is None and due >= start and not (OUT/f'{due}.json').exists():
            child = subprocess.Popen([sys.executable, '-u', '-m', 'sts2_rl.optim.it16_monitor']
                                     + (['--f9'] if start == 0 else []))
        if child is None:
            for i in range(start+20, due+1, 10):
                if (OUT/f'{i}.json').exists() and (OUT/f'history-{i}.pt').exists():
                    for j in (i-1, i):
                        (OUT/f'{j}.pt').unlink(missing_ok=True)
            if n >= end:
                return
        time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--f9', action='store_true')
    parser.add_argument('--rounds', type=int, help='Total training rounds including resumed rounds')
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error('--rounds must be positive')
    if args.f9:
        ROOT, OUT = Path('target/terminal_10m_f9'), Path('target/f9_eval/ppo')
        main(0, args.rounds or 50)
    else:
        main(100, args.rounds or 427)
