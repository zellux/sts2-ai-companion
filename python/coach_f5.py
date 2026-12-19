"""Live adapter and single end-to-end policy/value network."""
import os
from pathlib import Path

import torch

from sts2_rl.terminal_10m.checkpoint import migrate_inputs
from sts2_rl.terminal_10m.input_guard import InputGuard
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate
from coach_event_tags import DOLLS, event_tag, visible_tag
from coach_run import MENU
from coach_previews import with_previews


def checkpoint():
    if path := os.environ.get("SPIRE_COACH_F5"):
        return Path(path).expanduser()
    root = Path(__file__).resolve().parents[1]
    for folder in (root / "terminal-data", root / "target/terminal_10m_f5"):
        files = list(folder.glob("tier-[0-9]*.pt"))
        if files:
            return max(files, key=lambda p: int(p.stem.split("-")[1]))
    raise FileNotFoundError("Set SPIRE_COACH_F5 to a local F5 checkpoint")


class F5:
    def __init__(self):
        torch.set_num_threads(3)
        path = checkpoint()
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["format_version"] != 1 or data["settings"]["arm"] != "F5":
            raise ValueError("Expected terminal_10m F5")
        guard = InputGuard(Path.home() / ".local" / "state" / "spire-coach" / "inputs", live=True)
        self.encoder = RunEncoder(inputs_v2=True, guard=guard)
        self.net = RunTransformer(self.encoder, num_value_heads=5).eval()
        migrate_inputs(self.net, data["model"])
        self.net.load_state_dict(data["model"])
        print("End2End F5", path.name, "update", data["updates"], flush=True)

    @torch.inference_mode()
    def evaluate(self, states):
        obs = [self.encoder.encode(s) for s in states]
        policy, values = self.net(collate(obs, torch.device("cpu")))
        if not (torch.isfinite(policy.probs).all() and torch.isfinite(values).all()):
            raise ValueError("Invalid F5 prediction")
        return [(p[:len(o["action"].features)], v)
                for o, p, v in zip(obs, policy.probs.tolist(), values.tolist(), strict=True)]


def macro_action(a, index, screen, phase, *, event_offers=False):
    t, k = a["type"], a["kind"]
    f = a.get("features") or {}
    if t == "travel":
        return {"type": "choose_node", "point_type": k, **f}
    if t == "event":
        if phase == "ancient":
            return dict(type="ancient_option", index=index, relic_kind=f.get("relic_kind"))
        if event_offers:
            event = f.get("event_id") or k.split(".")[0].title().replace("_", "")
            offer = f.get("offer")
            if event == "DollRoom" and offer and offer.get("get_relic"):
                # The bridge hashes the English raw relic title, even on a localized client.
                k = DOLLS.get(offer["get_relic"], k)
            return dict(type="event_option", index=index, text_key=k, event_id=event, offer=offer,
                        tag=visible_tag(k, event, second=f.get("second", False)))
        return dict(type="event_option", index=index, text_key=k, tag=event_tag(k),
                    event_id=k.split(".")[0].title().replace("_", ""))
    if t == "camp":
        return dict(type="rest_option", index=index, kind="HEAL" if k == "REST" else k, **f)
    if t == "confirm":
        return dict(type="confirm_select")
    if t == "choose":
        if phase == "rewards":
            return dict(type="pick_card", card_index=index, **f)
        purpose = next((p for p in ("transform", "upgrade", "remove", "clone", "enchant")
                        if p in screen.lower()), "other")
        return dict(type="select_card", index=index, purpose=purpose, **f)
    if t == "reward":
        kind = {"SpecialCardReward": "special_card", "WaxRelicReward": "wax_relic"}.get(
            k, k.removesuffix("Reward").lower())
        return dict(type="claim_reward", reward_kind=kind,
                    gold=int(a["label"]) if kind == "gold" else 0, **f)
    if t == "buy":
        action = {"NMerchantCard": "buy_card", "NMerchantRelic": "buy_relic",
                  "NMerchantPotion": "buy_potion", "NMerchantCardRemoval": "remove_card"}[k]
        if f.get("index", 0) < 0:
            raise ValueError("Shop entry missing from game inventory")
        return dict(type=action, price=a["cost"], **f)
    if t == "skip":
        return dict(type="skip_reward", reward_kind="card")
    if t == "relic":
        return dict(type="take_relic", index=index, **f)
    if t == "bundle":
        return dict(type="select_bundle", index=index)
    if t in ("proceed", "leave_shop"):
        return dict(type="proceed")
    raise ValueError(f"Unknown option {t}")


class LiveAdapter:
    def __init__(self, *, event_offers=False):
        self.event_offers = event_offers
        self.shop = None
        self.open_reward = None
        self.skipped = set()

    def on_sent(self, state, index):
        """Remember only a card reward the automation actually opened and skipped."""
        if state.get("screen") not in ("NRewardsScreen", "NCardRewardSelectionScreen"):
            return
        a = state["actions"][index]
        room = (state["session"], state["act"], state["floor"])
        if state["screen"] == "NRewardsScreen":
            self.open_reward = ((room, a["id"]) if a["type"] == "reward"
                                and a["kind"] == "CardReward" and a.get("id") else None)
        elif self.open_reward:
            if a["type"] == "skip" and self.open_reward[0] == room:
                self.skipped.add(self.open_reward)
            self.open_reward = None

    def prepare(self, state):
        actions = state["actions"]
        if state["status"] == "play":
            if "lost_hp_this_turn" in state and any("preview_vars" in c for c in state["hand"]):
                state = with_previews(state)
            indices = list(live_candidates(state))
            combat = dict(state, actions=[state["actions"][i] for i in indices])
            combat.pop("run")
            return dict(state["run"], phase="combat", actions=[], combat=combat), indices
        screen = state["screen"]
        types = [a["type"] for a in actions]
        if screen == "StartRun":
            if len(types) != 1 or types[0] not in MENU:
                raise ValueError("Unsupported menu action")
            return None, [0]
        room = (state["session"], state["act"], state["floor"])
        if screen == "NMerchantInventory":
            self.shop = room
        if "shop" in types:
            return None, [types.index("proceed" if self.shop == room else "shop")]
        # Older bridges may include the grid behind an upgrade preview.
        # Upgrade previews are final even when the hidden cards still look selectable.
        if screen == "NDeckUpgradeSelectScreen" and "confirm" in types:
            if types.count("confirm") != 1:
                raise ValueError("Ambiguous upgrade preview")
            return None, [types.index("confirm")]
        if "confirm" in types and "choose" not in types:
            return None, [types.index("confirm")]
        # Ancient narration can present multiple equivalent advance controls.
        # Never encode narration as a relic or event choice.
        indices = [i for i, t in enumerate(types) if t != "dialogue"]
        if not indices:
            return None, [types.index("dialogue")]
        if "confirm" in types:
            # Keep card indices independent of the position of the UI button.
            indices = [i for i, t in enumerate(types) if t == "choose"]
            indices.append(types.index("confirm"))
        elif "reward" in types:
            # The game's global skip abandons the entire reward screen.
            indices = [i for i in indices if types[i] == "reward"
                       and (room, actions[i].get("id")) not in self.skipped]
            if not indices:
                for exit_type in ("proceed", "skip"):
                    if exit_type in types:
                        return None, [types.index(exit_type)]
                raise ValueError("Waiting for reward exit")
        if len(indices) == 1:
            return None, indices
        if screen == "NPlayerHand" and state.get("combat_view"):
            options = [dict(type="choose_done") if types[i] == "confirm" else
                       dict(type="choose_pick", card=actions[i]["features"]["card"])
                       for i in indices]
            combat = dict(state["combat_view"], actions=options, decision={})
            if "lost_hp_this_turn" in combat:
                combat = with_previews(combat)
            return dict(state["run"], phase="combat", actions=[], combat=combat), indices
        if "confirm" in types:
            phase = "card_select"
        elif "travel" in types:
            phase = "map"
        elif "event" in types:
            events = [a for a in actions if a["type"] == "event"]
            def ancient(a):
                f = a.get("features") or {}
                # Legacy plugins exposed only the offered relic.
                return f.get("ancient", bool(f.get("relic_kind")) and
                             not a["kind"].startswith("HUNGRY_FOR_MUSHROOMS."))
            phase = "ancient" if any(map(ancient, events)) else "event"
        elif "camp" in types:
            phase = "rest_site"
        elif "buy" in types or "leave_shop" in types:
            phase = "shop"
        elif "reward" in types or "Reward" in screen:
            phase = "rewards"
        elif "bundle" in types:
            phase = "bundles"
        elif "relic" in types:
            phase = "treasure"
        else:
            phase = "card_select"
        options = [macro_action(actions[i], j, screen, phase, event_offers=self.event_offers)
                   for j, i in enumerate(indices)]
        return dict(state["run"], phase=phase, actions=options), indices


def live_candidates(state):
    """Conservatively exclude explicit lethal costs without changing game indices."""
    for index, action in enumerate(state["actions"]):
        if action["type"] == "play" and state.get("session"):
            card = state["hand"][action["slot"]]
            preview = action.get("preview") or card.get("preview", {})
            # Legacy snapshots may not include HpLoss. Hemokinesis always pays 2 before damage.
            cost = preview.get("hp_loss", 2 if card["kind"] == "Hemokinesis" else 0)
            if cost > 0 and cost >= state["player"]["hp"]:
                continue
        yield index
