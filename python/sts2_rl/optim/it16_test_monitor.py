import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from . import it16_watch
from .it16_monitor import change_rates, decision, investigate, smooth, stratify, summarize


class Monitoring(TestCase):
    def test_phases(self):
        self.assertEqual(decision(dict(phase='rewards', actions=[dict(type='pick_card')])), 'card_reward')
        self.assertEqual(decision(dict(phase='rewards', actions=[dict(type='claim_reward')])), 'other')
        self.assertEqual(decision(dict(phase='card_select')), 'other')
        self.assertEqual(decision(dict(phase='rest_site')), 'rest_site')

    def test_bank(self):
        bank = stratify({1: [('shop', 1, i) for i in range(10)], 2: [('map', 2, 1)]}, 5)
        self.assertEqual(len(set(bank)), 5)
        with self.assertRaises(ValueError):
            stratify({}, 2)
        changed = change_rates(bank, np.zeros(5), np.ones(5))
        self.assertEqual(changed['all']['changed'], 5)
        self.assertEqual(changed['map']['acts'], [0, 1, 0])

    def test_probe(self):
        batch = SimpleNamespace(old_log_probs=np.log([.5,.5,.5]), masks=np.ones((3,1),bool),
                                advantages=np.array([[-1],[1],[0]]), returns=np.array([[0],[1],[1]]),
                                old_values=np.array([[0],[1],[0]]))
        data = summarize(batch, np.array(['map','map','shop']),
                         np.array([[np.log(.5),0],[np.log(.75),1],[np.log(.5),0]]))
        self.assertAlmostEqual(data['map']['approx_kl'], (.5-np.log(1.5))/2)
        self.assertEqual(data['map']['clip_fraction'], .5)
        self.assertEqual(data['map']['advantage_std'], 1)
        self.assertEqual(data['map']['explained_variance'], 1)
        self.assertIsNone(data['shop']['explained_variance'])
        json.dumps(data, allow_nan=False)

    def test_alert(self):
        bank = [('map', 2, None)]*100 + [('shop', 1, None)]*100
        changes = change_rates(bank, np.zeros(200), np.arange(200)<15)
        records = [dict(round=n, bank=changes) for n in range(110,251,10)]
        rows = [dict(mean_cleared=44, wins=250, size=512) for _ in range(250)]
        self.assertEqual(investigate(records, rows), ['map'])
        self.assertFalse(investigate(records[1:], rows))
        rows[-1]['mean_cleared'] = 5
        self.assertFalse(investigate(records, rows))

    def test_f9_pins_rounds_before_first_probe(self):
        with TemporaryDirectory() as tmp, mock.patch.object(it16_watch, 'OUT', Path(tmp)):
            p = Path(tmp)/'parent.pt'
            p.write_bytes(b'f9')
            for n in (0, 8, 9, 10):
                it16_watch.capture(dict(batches=[None]*n, path=p), start=0)
            self.assertEqual({f.name for f in Path(tmp).glob('*.pt')},
                             {'parent.pt', '9.pt', '10.pt'})

    def test_ema_and_rotation(self):
        raw = dict(w=torch.tensor([10.]))
        self.assertEqual(smooth(dict(w=torch.zeros(1)),raw)['w'].item(), 2.)
        self.assertEqual(raw['w'].item(), 10.)
        with TemporaryDirectory() as tmp, mock.patch.object(it16_watch, 'OUT', Path(tmp)):
            p = Path(tmp)/'trainer.pt'
            p.write_bytes(b'ok')
            for n in (118,119,120):
                it16_watch.capture(dict(batches=[None]*n, path=p))
            p.unlink()
            self.assertFalse((Path(tmp)/'118.pt').exists())
            for n in (119,120):
                self.assertEqual((Path(tmp)/f'{n}.pt').read_bytes(), b'ok')
