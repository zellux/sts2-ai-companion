"""Iteration 12 macro protocol. Preserve Cycle 5 offsets and the ONNX input names."""
from ..stage7_opt.protocol_7e import Cycle5MacroEncoder
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
from .it11_macro_search import MacroSearch


def potion_reward(st):
    return st["phase"] == "rewards" and any(
        a.get("reward_kind") == "potion" or a["type"] == "swap_potion" for a in st["actions"]
    )


def student_controls(st):
    from ..stage6.run_env import MAX_3ACT_ACTIONS

    return MacroSearch._net_controlled(st) or (
        1 < len(st["actions"]) <= MAX_3ACT_ACTIONS and potion_reward(st)
    )


class PotionEncoder(Cycle5MacroEncoder):
    def __init__(self):
        super().__init__()
        self.swap = self.action_feat_dim
        self.act_type_to_idx["swap_potion"] = self.swap
        # A one-hot discard ID acts as a learned lookup in cand_enc.0.
        self.action_feat_dim += 1 + self.num_potions

    def encode(self, run_state):
        obs = super().encode(run_state)
        for i, a in enumerate(run_state["actions"][:self.max_actions]):
            if a["type"] == "swap_potion":
                obs["action_potion_ids"][i] = self.s2.potion_to_idx.get(a["kind"], 1)
                drop = self.s2.potion_to_idx.get(a["discard_kind"], 1)
                obs["action_feats"][i, self.swap + 1 + drop] = 1
        return obs


class PotionPolicy(Cycle5OnnxMacroPolicy):
    def __init__(self, package_dir):
        super().__init__(package_dir)
        self.encoder = PotionEncoder()

    def _net_controlled(self, st):
        return student_controls(st)


def warm_start(ck):
    """Insert zero columns before card/relic/potion embeddings, keeping old logits."""
    import torch

    encoder = PotionEncoder()
    spec = encoder.tensor_spec()
    if ck["spec"] != dict(spec, action_feat_dim=encoder.swap):
        raise ValueError("Expected an It-11 macro checkpoint")
    state = ck["model_state_dict"].copy()
    key = "cand_enc.0.weight"
    w = state[key]
    zeros = w.new_zeros(w.shape[0], spec["action_feat_dim"] - encoder.swap)
    state[key] = torch.cat((w[:, :encoder.swap], zeros, w[:, encoder.swap:]), dim=1)
    return dict(ck, spec=spec, model_state_dict=state)
