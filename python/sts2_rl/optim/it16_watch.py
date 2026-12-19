"""Pin diagnostic inputs before F8 checkpoint rotation and launch isolated probes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('target/terminal_10m_f8')
OUT = Path('target/f8_eval/ppo')


def capture(state):
    n = len(state['batches'])
    if n >= 109 and n % 10 in (9, 0):
        dest = OUT/f'{n}.pt'
        boundary = n if n % 10 == 0 else n + 1
        if not dest.exists() and not (OUT/f'{boundary}.json').exists():
            os.link(state['path'], dest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    child = None
    while True:
        state = json.loads((ROOT/'state.json').read_text())
        n = len(state['batches'])
        capture(state)
        if child and child.poll() is not None:
            if child.returncode:
                raise RuntimeError(f'probe failed with status {child.returncode}')
            child = None
        due = n // 10 * 10
        if child is None and due >= 100 and not (OUT/f'{due}.json').exists():
            child = subprocess.Popen([sys.executable, '-u', '-m', 'sts2_rl.optim.it16_monitor'])
        if child is None:
            for i in range(120, due+1, 10):
                if (OUT/f'{i}.json').exists() and (OUT/f'history-{i}.pt').exists():
                    for j in (i-1, i):
                        (OUT/f'{j}.pt').unlink(missing_ok=True)
            if n >= 427:
                return
        time.sleep(5)


if __name__ == '__main__':
    main()
