"""Serialize only the F5 fields needed by the standalone curriculum dashboard."""
import json


def dashboard_data(chart):
    rows = chart.get("training", [])
    if chart["config"]["arm"] not in ("F5", "F6", "F7", "F8", "F9") or not rows or "fields" in chart:
        return chart
    chart = chart.copy()
    # All rounds feed the plots. Only the first and last 20 can appear in the table.
    fields = ("round size target hits first_wins boss_arrivals boss_passes wins "
              "median_reached median_cleared mean_cleared entropy explained_variance "
              "policy_kl early_stop optimizer_steps planned_steps").split()
    details = "games truncations optimized_transitions transitions actor_loss value_loss".split()
    heads = "head_explained_variance head_weights head_valid_steps head_value_loss".split()
    if chart["config"]["arm"] in ("F8", "F9"):
        heads.extend(["learning_rate", "next_lr", "sample_usage", "grad_clip_rate"])
    if chart["config"]["arm"] == "F9":
        heads.extend(["victory_short_std", "victory_long_std", "victory_sign_disagreement"])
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
