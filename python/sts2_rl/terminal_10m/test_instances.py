import unittest

import torch

from combat import Combat
from .instances import visible_ids
from .model import RunTransformer
from .observation import RunEncoder, collate
from .rollout_pool import _pack_observations, _unpack_observations
from .test_env import run_state


class InstanceTests(unittest.TestCase):
    def test_reshuffle(self):
        enc = RunEncoder(f6=True, card_instances=True)
        with Combat() as engine:
            combat = engine.reset(1, "SHRINKER_BEETLE_WEAK", deck=["Rampage", "Rampage"], no_relic=True)
            state = dict(run_state("combat"), combat=combat)
            opening = enc.encode(state)
            self.assertEqual(opening["hand"].ids[-1].tolist(), [1, 2])
            self.assertEqual(len(set(opening["hand"].ids[0])), 1)
            ids = {c["id"]: i + 1 for i, c in enumerate(combat["hand"])}
            played = []
            for _ in range(3):
                obs = enc.encode(state)
                actions = state["combat"]["actions"]
                i = next((j for j, a in enumerate(actions) if a["type"] == "play"), 0)
                played.append(ids.get(actions[i].get("card_id"), 0))
                self.assertEqual(obs["action"].ids[-1][i], played[-1])
                nxt = dict(run_state("combat"), combat=engine.step(i))
                enc.advance(state, i, nxt, obs)
                state = nxt
            obs = enc.encode(state)
            expected = [ids[c["id"]] for c in state["combat"]["hand"]]
            self.assertEqual(sorted(expected), [1, 2])
            self.assertEqual(obs["hand"].ids[-1].tolist(), expected)
            self.assertEqual(obs["turn_hand"].ids[-1].tolist(), [1, 2] + expected)
            self.assertEqual(obs["history"].ids[-1].tolist(), [0] + played)
            self.assertEqual(played[-1], 0)
            macro = run_state("map", [{"type": "proceed"}])
            enc.advance(state, 0, macro, obs)
            self.assertNotIn("_card_instances", macro)
            self.assertEqual(enc.encode(macro)["action"].ids[-1].tolist(), [0])
            rows = _unpack_observations(_pack_observations([obs, enc.encode(macro)] * 3))
            model = RunTransformer(enc, width=32, layers=1, heads=4)
            policy, _ = model(collate(rows, torch.device("cpu")))
            policy.logits[:, 0].sum().backward()
            self.assertGreater(model.instance_projection.weight.grad.norm().item(), 0)

    def test_selection_and_engine_id_renaming(self):
        for a, b in ((0, 3), (800, 71)):
            state = dict(combat=dict(hand=[dict(id=a)], actions=[
                dict(type="choose_pick", card_id=b, card=dict(id=b)),
                dict(type="choose_pick", card=dict(id=a)), dict(type="choose_done")]))
            mapping, hand, actions = visible_ids(state)
            self.assertEqual(hand.tolist(), [1])
            self.assertEqual(actions.tolist(), [2, 1, 0])
            self.assertEqual(mapping, {a: 1, b: 2})
            self.assertNotIn("_card_instances", state)
