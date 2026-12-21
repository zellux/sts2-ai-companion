"""Read-only F8 and F9 probes. Keep the observations and checkpoint copies outside Git."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch

from combat import Combat
from ..terminal_10m import f7
from ..terminal_10m.curriculum import CurriculumEnv, MULTI_HEAD
from ..terminal_10m.env import legal_actions
from ..terminal_10m.evaluate import load_split
from ..terminal_10m.learning import MultiHeadTrainingBatch, policy_episodes
from ..terminal_10m.model import RunTransformer
from ..terminal_10m.observation import RunEncoder, collate

KINDS = ('combat', 'card_reward', 'shop', 'map', 'rest_site', 'event')
ROOT = Path('target/terminal_10m_f8')
OUT = Path('target/f8_eval/ppo')
START = 100
ARM = "F8"


def decision(state):
    phase = state['phase']
    if phase == 'rewards' and any(a['type'] == 'pick_card' for a in legal_actions(state)):
        return 'card_reward'
    return phase if phase in KINDS else 'other'


class TaggedEncoder(RunEncoder):
    def encode(self, state):
        obs = super().encode(state)
        self.tags[id(obs)] = decision(state), state['act_index'] + 1
        return obs


def collect(model, encoder, seeds, greedy=False):
    encoder.tags = {}
    records = {}
    with ExitStack() as stack:
        envs = [CurriculumEnv(stack.enter_context(Combat()), 2500, MULTI_HEAD, records)
                for _ in range(min(16, len(seeds)))]
        episodes = policy_episodes(envs, encoder, seeds, model, next(model.parameters()).device,
                                   greedy=greedy)
    print('checked', sum(len(ep.choices) for ep in episodes), 'errors 0', flush=True)
    return episodes, [records[s] for s in seeds]


def stratify(groups, size):
    rng = random.Random(16)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < size:
        available = [g for g in groups.values() if g]
        if not available:
            raise ValueError('insufficient unique multi-action observations')
        rng.shuffle(available)
        for group in available[:size-len(chosen)]:
            chosen.append(group.pop())
    return chosen


def make_bank(model, encoder, digest):
    torch.manual_seed(16)
    episodes, _ = collect(model, encoder, [f'F8BANK{i}' for i in range(96)])
    groups = defaultdict(list)
    seen = set()
    for ep in episodes:
        for obs in ep.observations:
            kind, act = encoder.tags[id(obs)]
            if kind not in KINDS or len(obs['action'].features) < 2:
                continue
            key = hashlib.sha256(pickle.dumps(obs, protocol=5)).digest()
            if key not in seen:
                groups[kind, act].append((kind, act, obs))
                seen.add(key)
    print({k: len(v) for k, v in groups.items()})
    bank = stratify(groups, 10000)
    torch.save((digest, bank), OUT/'bank.tmp')
    (OUT/'bank.tmp').replace(OUT/'bank.pt')
    return bank


def weights(n, digest):
    path = ROOT/f'tier-{n:03}.pt' if n else ROOT/'initial.pt'
    if not path.exists():
        path = OUT/f'{n}.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ck['settings']
    if (ck['updates'] != n or cfg['arm'] != ARM or ck['input_version'] != 3
            or cfg['vocabulary_sha256'] != digest):
        raise ValueError(f'incompatible {ARM} checkpoint R{n}')
    return ck['model']


def setup(device):
    torch.set_num_threads(1)
    engine, digest = f7.preflight()
    encoder = TaggedEncoder(f6=True, event_offers=True, guard=f7.configure(engine, OUT.parent))
    model = RunTransformer(encoder, num_value_heads=5, value_logits=True).to(device).eval()
    model.load_state_dict(weights(START, digest))
    return model, encoder, digest


@torch.no_grad()
def infer(model, observations, actions=None):
    device = next(model.parameters()).device
    results = []
    for i in range(0, len(observations), 128):
        policy, _ = model(collate(observations[i:i+128], device))
        if actions is None:
            results.append(policy.logits.argmax(-1))
        else:
            a = torch.as_tensor(actions[i:i+128], device=device)
            results.append(torch.stack([policy.log_prob(a), policy.entropy()], 1))
    return torch.cat(results).cpu().numpy()


def change_rates(bank, previous, current):
    result = {}
    kinds = np.array([k for k, _, _ in bank])
    acts = np.array([a for _, a, _ in bank])
    for kind in ('all', *KINDS):
        mask = kinds == kind if kind != 'all' else np.ones(len(bank), bool)
        result[kind] = dict(count=int(mask.sum()), acts=np.bincount(acts[mask], minlength=4)[1:].tolist(),
                            changed=int((previous[mask] != current[mask]).sum()))
    return result


def summarize(batch, tags, prediction):
    delta = prediction[:, 0].astype(float) - batch.old_log_probs
    shift = np.expm1(delta)
    stats = {}
    for kind in ('all', *KINDS, 'other'):
        mask = tags == kind if kind != 'all' else np.ones(len(tags), bool)
        mask &= batch.masks[:, -1]
        if not mask.any():
            continue
        y = batch.returns[mask, -1]
        residual = y - batch.old_values[mask, -1]
        ev = 1 - float(residual.var()/y.var()) if y.var() > 1e-12 else None
        stats[kind] = dict(count=int(mask.sum()), approx_kl=float((shift-delta)[mask].mean()),
                           clip_fraction=float((np.abs(shift[mask]) > .2).mean()),
                           entropy=float(prediction[mask, 1].mean()), explained_variance=ev,
                           advantage_std=float(batch.advantages[mask, -1].std()))
    return stats


def sample_probe(n, model, encoder, digest, raw):
    model.load_state_dict(weights(n-1, digest))
    torch.manual_seed(16)
    episodes, progress = collect(model, encoder, [f'F8PROBE{i}' for i in range(48)])
    batch = MultiHeadTrainingBatch.build(episodes, progress, num_heads=5)
    tags = np.array([encoder.tags[id(o)][0] for o in batch.observations])
    model.load_state_dict(raw)
    return summarize(batch, tags, infer(model, batch.observations, batch.actions))


def dev(model, encoder):
    seeds, _ = load_split('dev')
    episodes, _ = collect(model, encoder, seeds, greedy=True)
    if any(e.end.truncation for e in episodes):
        raise ValueError('truncated dev comparison')
    return [e.end.state['phase'] == 'victory' for e in episodes]


def smooth(previous, raw):
    return {k: torch.lerp(previous[k], v, .2) if v.is_floating_point() else v
            for k, v in raw.items()}


def save_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, allow_nan=False))
    temp.replace(path)


def measure(n, model, encoder, digest, bank):
    raw = weights(n, digest)
    model.load_state_dict(raw)
    actions = infer(model, [obs for _, _, obs in bank])
    record = dict(round=n)
    ema = raw
    if n == 0:
        baseline = dev(model, encoder)
        save_json(OUT/'baseline.json', baseline)
        record['dev'] = dict(runs=len(baseline), raw=sum(baseline))
    if n > START:
        prev = torch.load(OUT/f'history-{n-10}.pt', map_location='cpu', weights_only=True)
        record['bank'] = change_rates(bank, prev['actions'].numpy(), actions)
        print('bank', record['bank'], flush=True)
        ema = smooth(prev['ema'], raw)
        record['probe'] = sample_probe(n, model, encoder, digest, raw)
        print('probe', record['probe'], flush=True)
        if ARM == 'F9' or n == START+10 or n % 20 == 0:
            first = dev(model, encoder)
            model.load_state_dict(ema)
            second = dev(model, encoder)
            record['dev'] = dict(runs=len(first), raw=sum(first), ema=sum(second),
                                 both=sum(x and y for x, y in zip(first, second, strict=True)))
            if ARM == 'F9':
                baseline = json.loads((OUT/'baseline.json').read_text())
                record['dev']['parent_both'] = sum(x and y for x, y in zip(first, baseline, strict=True))
    torch.save(dict(actions=torch.from_numpy(actions), ema=ema), OUT/'history.tmp')
    (OUT/'history.tmp').replace(OUT/f'history-{n}.pt')
    save_json(OUT/f'{n}.json', record)
    print('completed', n, record.get('dev'), flush=True)


def investigate(records, rows):
    """Return types with sustained churn during a flat 150-round training window."""
    recent = records[-15:]
    if len(recent) < 15 or 'bank' not in recent[0]:
        return []
    end = recent[-1]['round']
    if [r['round'] for r in recent] != list(range(end-140, end+1, 10)):
        return []
    window = rows[end-150:end]
    if len(window) != 150:
        return []
    blocks = [window[i:i+50] for i in (0, 50, 100)]
    rates = [sum(b['wins'] for b in block)/sum(b['size'] for b in block) for block in blocks]
    floors = [sum(b['mean_cleared'] for b in block)/50 for block in blocks]
    if max(rates)-min(rates) > .015 or max(floors)-min(floors) > .6:
        return []
    return [k for k in ('all', *KINDS)
            if all(r['bank'][k]['count'] and r['bank'][k]['changed'] >= .15*r['bank'][k]['count'] for r in recent)]


def run(device):
    OUT.mkdir(parents=True, exist_ok=True)
    model, encoder, digest = setup(device)
    if ARM == 'F9' and not (OUT/'bank.pt').exists():
        raise ValueError('F9 requires the existing F8 state bank')
    if not (OUT/'bank.pt').exists():
        make_bank(model, encoder, digest)
    # Trusted local encoder output only. Never load an uploaded observation bank.
    version, bank = torch.load(OUT/'bank.pt', weights_only=False)
    if version != digest or len(bank) != 10000:
        raise ValueError('wrong bank')
    rows = json.loads((ROOT/'state.json').read_text())['batches']
    last = len(rows)
    records = []
    for n in range(START, last+1, 10):
        path = OUT/f'{n}.json'
        if not path.exists():
            measure(n, model, encoder, digest, bank)
        records.append(json.loads(path.read_text()))
        if n > START:
            records[-1]['investigate'] = investigate(records, rows)
            save_json(ROOT/'ppo.json', records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--f9', action='store_true')
    args = parser.parse_args()
    if args.f9:
        ROOT, OUT = Path('target/terminal_10m_f9'), Path('target/f9_eval/ppo')
        ARM, START = 'F9', 0
    run(args.device)
