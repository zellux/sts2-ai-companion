"""Serialize only the five-head fields needed by the standalone curriculum dashboard."""
import json


def dashboard_data(chart):
    rows = chart.get("training", [])
    if chart["config"]["arm"] not in ("F5", "F6", "F7", "F8", "F9", "F10") or not rows or "fields" in chart:
        return chart
    chart = chart.copy()
    # All rounds feed the plots. Only the first and last 20 can appear in the table.
    fields = ("round size target hits first_wins boss_arrivals boss_passes wins "
              "median_reached median_cleared mean_cleared entropy explained_variance "
              "policy_kl early_stop optimizer_steps planned_steps").split()
    if chart["config"]["arm"] in ("F7", "F8", "F9", "F10"):
        fields.extend(("aux_loss", "aux_samples", "aux_losses"))
    details = "games truncations optimized_transitions transitions actor_loss value_loss".split()
    heads = "head_explained_variance head_weights head_valid_steps head_value_loss".split()
    chart["training"] = [
        [row.get(k) for k in fields + (details if i == 0 or i >= len(rows) - 20 else [])]
        for i, row in enumerate(rows)
    ]
    chart["fields"] = fields + details
    chart["heads"] = {k: rows[-1].get(k) for k in heads}
    return chart


def render_dashboard(template, chart):
    data = json.dumps(dashboard_data(chart), separators=(",", ":"), allow_nan=False)
    return template.replace("__DATA__", data.replace("<", r"\u003c"))


def compact_live_page(page):
    """Support snapshots published by older, still running trainers."""
    prefix, marker, rest = page.partition("const data = ")
    encoded, end, suffix = rest.partition(";\n")
    if not marker or not end or "if (data.fields" not in suffix:
        return page
    chart = json.loads(encoded)
    if "fields" in chart:
        return page
    return prefix + marker + render_dashboard("__DATA__", chart) + end + suffix

def with_attack_scores(chart, directory):
    """Attach the latest completed fixed-panel evaluation, never a fitted readout."""
    if chart["config"]["arm"] not in ("F7", "F8", "F9", "F10"):
        return chart
    last = chart["training"][-1]["round"] if chart["training"] else 0
    for path in sorted((directory / "probes").glob("round-*.json"), reverse=True):
        try:
            report = json.loads(path.read_text())
            if report["round"] <= last and "trained_head" in report["scores"]:
                return dict(chart, attack=dict(round=report["round"], counts=report["holdout"],
                                               scores=report["scores"]["trained_head"]))
        except (OSError, ValueError, KeyError):
            continue
    return chart
