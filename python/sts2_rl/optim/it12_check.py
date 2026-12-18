"""Run protocol and warm-start checks with python -m sts2_rl.optim.it12_check."""
import numpy as np
import torch

from ..stage5.model import MacroCandidateActorCritic
from ..stage7_opt.protocol_7e import Cycle5MacroEncoder
from .it12_potions import PotionEncoder, student_controls, warm_start


def check():
    torch.manual_seed(12)
    old, new = Cycle5MacroEncoder(), PotionEncoder()
    kinds = list(new.s2.potion_to_idx)[2:5]
    reward = dict(type="claim_reward", kind=kinds[0], reward_kind="potion")
    skip = dict(reward, type="skip_reward")
    st = dict(hp=50, max_hp=80, gold=200, act_index=1, act_floor=3, total_floor=20,
              phase="rewards", actions=[skip, reward])
    assert student_controls(st)
    assert not student_controls(dict(st, actions=[dict(skip, reward_kind="gold"),
                                                  dict(reward, reward_kind="gold")]))
    x, y = old.encode(st), new.encode(st)
    for k in x:
        np.testing.assert_array_equal(x[k], y[k][:, :new.swap] if k == "action_feats" else y[k])
    a = MacroCandidateActorCritic(old.tensor_spec())
    b = MacroCandidateActorCritic(new.tensor_spec())
    b.load_state_dict(warm_start(dict(spec=a.spec, model_state_dict=a.state_dict()))["model_state_dict"])

    def forward(model, obs):
        return model.forward_dict({k: torch.from_numpy(v)[None] for k, v in obs.items()})

    for before, after in zip(forward(a, x), forward(b, y)):
        torch.testing.assert_close(before, after)
    swaps = [dict(reward, type="swap_potion", discard_kind=k) for k in kinds[1:]]
    full = dict(st, actions=[skip, *swaps])
    assert student_controls(full)
    obs = new.encode(full)
    for i in (1, 2):
        assert obs["action_feats"][i, new.swap] == 1
        assert obs["action_potion_ids"][i] == new.s2.potion_to_idx[kinds[0]]
        assert obs["action_feats"][i, new.swap + 1 + new.s2.potion_to_idx[kinds[i]]] == 1
    logits, _ = forward(b, obs)
    (logits[0, 1] - logits[0, 2]).backward()
    assert b.cand_enc[0].weight.grad[:, new.swap+1:new.action_feat_dim].abs().sum() > 0
    print("It-12 routing, IDs, warm-start parity and discard gradients passed")


if __name__ == "__main__":
    check()
