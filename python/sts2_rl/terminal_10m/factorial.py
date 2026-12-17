"""Paired F5 gameplay audit. Units are seed blocks, never independent arms."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic

import torch

from combat import Combat
from ..optim.it12_boss_search import predict
from . import checkpoint
from .curriculum import CurriculumEnv, VICTORY
from .env import legal_actions
from .evaluate_boss import sha256
from .model import RunTransformer
from .observation import RunEncoder

ARMS = ('base', 'cinder', 'eye', 'both')


def setup(engines, seed, model, encoder, device, mode):
    envs = [CurriculumEnv(e, 2500, VICTORY, {}) for e in engines]
    for env in envs:
        env.reset(seed)
    while True:
        state = envs[0].current.state
        if any(e.current.state != state for e in envs):
            raise RuntimeError(f"prefix mismatch at {seed}")
        if state['phase'] == 'map':
            break
        if envs[0].current.done:
            return None
        probs = predict([state], model, encoder, device)[0]
        for env in envs:
            env.step(probs.index(max(probs)))
    deck = state['deck']
    if any(c['id'] in ('CINDER', 'EVIL_EYE') for c in deck):
        return None
    edits = []
    for starter, new in [('STRIKE_IRONCLAD', 'CINDER'), ('DEFEND_IRONCLAD', 'EVIL_EYE')]:
        slot = next((j for j, c in enumerate(deck) if c['id'] == starter and not c['upgraded']), None)
        if slot is None:
            return None
        edits.append(dict(id=new, index=slot) if mode == 'replace' else dict(id=new))
    for arm, env in enumerate(envs):
        changes = [edit for i, edit in enumerate(edits) if arm & (1 << i)]
        updated = env.engine.run_deck_probe(changes)
        ids = [c['id'] for c in deck]
        for edit in changes:
            if 'index' in edit:
                ids[edit['index']] = edit['id']
            else:
                ids.append(edit['id'])
        if ids != [c['id'] for c in updated['deck']] or any(
                updated[k] != v for k, v in state.items() if k not in ('snapshot_id', 'deck')):
            raise RuntimeError(f"invalid intervention at {seed}")
        env.current = replace(env.current, state=updated)
    return envs


def play(envs, model, encoder, device):
    active = dict(envs)
    counts = {key: dict(cinder=0, eye=0, together=0, sequence=0) for key in envs}
    seen, played = set(), set()
    while active:
        states = {k: e.current.state for k, e in active.items()}
        keys = [k for k, s in states.items() if len(legal_actions(s)) > 1]
        probs = predict([states[k] for k in keys], model, encoder, device)
        choices = {k: p.index(max(p)) for k, p in zip(keys, probs, strict=True)}
        for key, state in states.items():
            action = choices.get(key, 0)
            if state['phase'] == 'combat':
                combat = state['combat']
                turn = (key, state['total_floor'], combat['round'])
                hand = [c['kind'] for c in combat['hand']]
                if 'Cinder' in hand and 'EvilEye' in hand and turn not in seen:
                    counts[key]['together'] += 1
                    seen.add(turn)
                act = combat['actions'][action]
                if act['type'] == 'play':
                    card = hand[act['slot']]
                    if card == 'Cinder':
                        counts[key]['cinder'] += 1
                        played.add(turn)
                    if card == 'EvilEye':
                        counts[key]['eye'] += 1
                        counts[key]['sequence'] += int(turn in played)
            if active[key].step(action).done:
                del active[key]
    return {k: dict(win=int(e.current.state['phase'] == 'victory'), floor=e.progress.cleared,
                    passes=e.progress.passes, truncation=e.current.truncation, **counts[k])
            for k, e in envs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--count', type=int, default=128)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--mode', choices=['replace','append'], default='replace')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.out.exists() or min(args.batch, args.count) < 1:
        parser.error('provide a new output path and positive counts')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    encoder = RunEncoder()
    model = RunTransformer(encoder)
    path = Path('target/terminal_10m_f5/tier-580.pt')
    checkpoint.load_weights(path, model)
    model.eval().to(device)
    report = dict(checkpoint=sha256(path), mode=args.mode, skipped=[], games={})
    start = monotonic()
    with ExitStack() as stack:
        engines = [[stack.enter_context(Combat()) for _ in ARMS] for _ in range(min(args.batch,args.count))]
        for offset in range(0, args.count, args.batch):
            envs = {}
            for i, group in enumerate(engines[:args.count-offset]):
                seed = f'F5GAMEPAIR{offset+i}'
                block = setup(group, seed, model, encoder, device, args.mode)
                if block is None:
                    report['skipped'].append(seed)
                    continue
                envs.update({(seed, arm): e for arm, e in zip(ARMS, block, strict=True)})
            print('start', offset, len(envs), flush=True)
            for (seed, arm), row in play(envs, model, encoder, device).items():
                report['games'].setdefault(seed, {})[arm] = row
            args.out.write_text(json.dumps(report) + '\n')
            print(len(report['games']), 'blocks in', round(monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    main()
