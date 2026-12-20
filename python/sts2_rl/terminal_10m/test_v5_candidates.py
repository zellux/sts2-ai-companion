"""Bridge-to-policy regressions for F8 v5 public macro choices."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from combat import Combat

from .event_inputs import ROLES
from .input_guard import InputGuard
from .observation import RunEncoder, collate


# Two full-belt screens on a v4 R40 trajectory, using the original action IDs.
PREFIX = [1,2,0,2,1,0,1,3,0,4,6,2,0,0,1,0,2,0,0,0,2,0,3,3,0,6,3,0,1,
          4,0,1,1,1,8,0,2,2,2,3,0,3,3,0,0,1]


class CandidateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enc = RunEncoder(v5=True, f6=True, event_offers=True, guard=InputGuard(Path(temp.name)))

    def test_exchange(self):
        for n, phase in [(29, 'rewards'), (46, 'shop')]:
            with self.subTest(phase=phase), Combat() as old, Combat() as new:
                a = old.run_reset('V4IMPACT000045')
                b = new.run_reset('V4IMPACT000045', swap_potions=True)
                for i in PREFIX[:n]:
                    a, b = old.run_step(i), new.run_step(i)
                self.assertEqual(b['phase'], phase)
                self.assertEqual(a['actions'], b['actions'][:len(a['actions'])])
                self.assertNotIn('swap_potion', [x['type'] for x in a['actions']])
                actions = b['actions']
                added = actions[len(a['actions']):]
                self.assertGreaterEqual(len(added), 3)
                enc = self.enc.encode(b)
                x = collate([enc], 'cpu')['action']
                table = self.enc.combat.protocol.potion_to_idx
                held = {p['slot']: p['kind'] for p in b['potions']}
                for i, action in enumerate(added, start=len(a['actions'])):
                    self.assertEqual(action['type'], 'swap_potion')
                    self.assertTrue(x.mask[0,i])
                    self.assertEqual(x.ids[2][0,i], table[action['kind']])
                    for role, key in [('get_potion','kind'), ('give_potion','discard_kind')]:
                        self.assertEqual(x.ids[3+list(ROLES).index(role)][0,i], table[action[key]])
                    self.assertEqual(held[action['discard_slot']], action['discard_kind'])
                    self.assertAlmostEqual(float(x.features[0,i,-26]),(action['discard_slot']+1)/5)
                pick = len(a['actions']) + 1
                action = actions[pick]
                after = new.run_step(pick)
                held[action['discard_slot']] = action['kind']
                self.assertEqual(held, {p['slot']: p['kind'] for p in after['potions']})
                self.assertEqual(b['gold'] - after['gold'], action.get('price', 0))
                self.enc.encode(after)
                malformed = deepcopy(b)
                malformed['actions'][pick]['discard_slot'] = 99
                with self.assertRaises(ValueError):
                    list(self.enc.inputs.event_rows(malformed))

    def test_serial_policy(self):
        from .env import FullRunEnv
        from .learning import _episode_steps, Choice
        with Combat() as engine:
            env = FullRunEnv(engine)
            for version in (5, 4):
                enc = self.enc if version == 5 else RunEncoder(f6=True, event_offers=True, v4=True)
                trajectory = _episode_steps(env, enc, "V4IMPACT000045")
                next(trajectory)
                for action in PREFIX[:29]:
                    state, _ = trajectory.send(Choice(action))
                self.assertEqual(any(a["type"] == "swap_potion" for a in state["actions"]), version == 5)
                trajectory.close()

    def test_scroll_boxes(self):
        with Combat() as engine:
            s = engine.run_reset('SBOX0005')
            i = next(i for i,a in enumerate(s['actions']) if a.get('relic_id') == 'SCROLL_BOXES')
            s = engine.run_step(i)
            self.assertEqual(len(s['actions']), 2)
            self.assertEqual([len(a['cards']) for a in s['actions']], [3,3])
            x = self.enc.encode(s)['action'].features[:, -80:-32]
            self.assertFalse(np.array_equal(x[0], x[1]))
            swapped = deepcopy(s)
            for a,b in zip(swapped['actions'],reversed(s['actions'])):
                a['cards'] = b['cards']
            y = self.enc.encode(swapped)['action'].features[:, -80:-32]
            np.testing.assert_array_equal(y, x[::-1])
            end = engine.run_step(0)
            self.assertEqual(end['deck'][len(s['deck']):], s['actions'][0]['cards'])
