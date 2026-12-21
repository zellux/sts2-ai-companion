"""Stage a hash-locked two-model variant of the project V1 evaluator."""
from pathlib import Path
from hashlib import sha256

main=Path.home()/"projects/sts2-ai-companion"
s=(main/"python/sts2_rl/terminal_10m/bench_compare.py").read_text()
if sha256(s.encode()).hexdigest()!="11a0952d26c36e31ae8e8a25c0db605aa3705eab64d843c553a269370be24014":
    raise RuntimeError("Use bench_compare.py from 33d67b7")
s=s[:s.index("BASE =")] + '''MAIN = Path.home()/"projects/sts2-ai-companion"
BASE = MAIN/"target/benchmark_v1"
RT = MAIN/"target/compare363"
OUT = Path("scores")
WEIGHTS = {
    "F8-120": (Path("../terminal_10m_f8/tier-120.pt"), "941c2cdd25d6d3d11d49af80194d43e6f22b3e4296e11175cd8a4828c3354a89"),
    "F9A-186": (Path("../f9_search_distill/epoch-3.pt"), "1035227160c41a9786c383e6ad7fc7a5c771e1d21cf7d0cfc84c2c3605dc61fe"),
}
''' + s[s.index("CPU ="):]
s=s.replace('cfg = payload["settings"]','''if key == "F9A-186":
            if (payload["arm"],payload["updates"],payload["input_version"],payload["parent"]) != ("F9A",186,3,"../terminal_10m_f8/tier-120.pt"):
                raise ValueError(key)
            enc = RunEncoder(f6=True,event_offers=True,guard=guard if strict else None)
            model = RunTransformer(enc,num_value_heads=5)
            model.load_state_dict(payload["model"],strict=True)
            MODELS[key] = model.eval(),enc
            continue
        cfg = payload["settings"]''')
s=s.replace('    save(OUT/"config.json",config)','''    reference=json.loads((RT/"additional/config.json").read_text())
    assert all(config[k]==reference[k] for k in ("bridge","protocol"))
    if not (OUT/"config.json").exists():
        save(OUT/"config.json",config)''')
s=s.replace('bosses = [set()', 'finals = [None]*len(seeds)\n        bosses = [set()').replace('bosses[i].add(s["act_index"]+1)','''bosses[i].add(s["act_index"]+1)
                    if s["act_index"]==2:
                        finals[i]=s["combat"]["encounter"]''').replace('boss=sorted(bosses[i])','boss=sorted(bosses[i]),final=finals[i]').replace('Path("target/bench-tactical/release/combat-bridge")','(MAIN/"target/bench-tactical/release/combat-bridge")').replace('for name in "EFD"','for name in "DEF"')
Path("run.py").write_text(s)
# Preserve V1 formulas, validation, bootstrap and grouping. The historical
# F6 parity check only applies to a cohort containing the reference.
s=(main/"python/sts2_rl/terminal_10m/bench_comparison_report.py").read_text()
if sha256(s.encode()).hexdigest()!="3d36dd5a14f927a1c84d0819d9414c09d8bc46f470f56e8bf24c022024ae94db":
    raise RuntimeError("Use bench_comparison_report.py from 33d67b7")
s=s[:s.index('RT =')] + '''RT = REPORT = Path(".")
BASE = Path.home()/"projects/sts2-ai-companion/target/benchmark_v1"
MODELS = ["F8-120","F9A-186"]
PAIRS = [(0,1)]


''' + s[s.index('def read('):]
s=s.replace('[RT/"scores",RT/"additional"]','[RT/"scores"]')
s=s[:s.index('    check(all(stats["F6-087"]')] + s[s.index('    shared ='):]
s=s.replace('    report["refreshed"] = refreshed','''    from audit import augment
    augment(report, runs, shared, roots[MODELS[0]], rows, paired)
    report["refreshed"] = refreshed''')
Path("aggregate.py").write_text(s)
