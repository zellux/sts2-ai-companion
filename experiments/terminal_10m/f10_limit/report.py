def summarize(batches):
    report = {}
    for a in range(11):
        parts = [b for b in batches if b["level"] == a]
        rows = [r for b in parts for r in b["rows"]]
        assert [r["seed"] for r in rows] == [f"X43ASC{i:06}" for i in range(len(rows))]
        g = sum(r["search"]["win"] > r["greedy"]["win"] for r in rows)
        l = sum(r["search"]["win"] < r["greedy"]["win"] for r in rows)
        d = dict(n=len(rows), gains=g, losses=l, delta_pp=100*(g-l)/len(rows),
                 checked=sum(b["checked"] for b in parts), errors=sum(b["errors"] for b in parts),
                 searches=sum(r["searches"] for r in rows), overrides=sum(r["overrides"] for r in rows))
        for arm in ("greedy","search"):
            d[arm] = dict(wins=sum(r[arm]["win"] for r in rows),
                          trunc=sum(r[arm]["trunc"] for r in rows),
                          final=sum(bool(r[arm]["bosses"]) for r in rows),
                          second=sum(len(r[arm]["bosses"])==2 for r in rows))
        report[a] = d
    return report
