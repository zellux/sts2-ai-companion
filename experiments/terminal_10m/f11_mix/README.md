# F11 mixed ascensions

One Ironclad policy continues [F10 R400](../f9_gamma1/r400.json) (absolute
checkpoint 1200). R425 was saved but had no corresponding benchmark at launch.
F11 starts its own round counter at zero and skips the seeds used through R425.
The seed prefix stays F6HUD. Exploration traffic files keep absolute numbering
(1201 for R1). The rolling card and relic controllers start with F10 R351–400.
The dashboard's arm field still describes the F8 optimizer family. Identify
this run by experiment F11 and input version 7.

The ten new run features are indicators for A1 through A10 being active.
The shared linear projection sums their learned columns. All ten columns and
their AdamW moments start at zero. Both heads see the same run token.
Use AscensionEncoder for v7 inference, including A0. Older v5 encoders cannot
load these checkpoints. Each worker checks every returned level against the
assignment before encoding. A10 requires final victory to count Act 3 as passed.

Half the 512-game budget is uniform. The rest is proportional to
`(1 + a/5) sqrt(p (1-p))` using the previous ten rounds with one pseudo-win
and one pseudo-loss per difficulty. Counts use largest remainders, then a
seeded shuffle. The five milestone heads, pooled weighting, exploration split,
gamma 1 and lambda 0.95 continue from F10. Compare per-level results in
`boost/curve.json` under `training[].ascensions[0..10]`. The changing mixture
makes pooled win rates unsuitable for measuring improvement.

## Runtime

Apply once in a fresh sibling of the frozen 4090 F10 directory `f9_gamma1`.
Use its source tree, virtual environment link, contracts, simulator, calibration,
cards and probes. Do not copy its locks, HOLD, state or checkpoints. The
runtime patch targets the exploration trainer, which includes a policy hook
and a KL underflow fix absent from the generic trainer. It requires the
deployed exploration version of the wide-action optimization from 1a3ef82.
Place the files here in the new runtime root, then run in Bash.

```bash
d=python/sts2_rl/terminal_10m
echo "d09c38cc12db956439670ee3c763352dc8538fefe3f6507859a63a8ee0c80eaa  $d/learning.py" | sha256sum -c -
mkdir boost
cp ../f9_gamma1/boost/traffic-{1151..1200}.json boost/
cp ascension.py "$d/"
patch -d "$d" -p1 <runtime.patch
export PATH="$HOME/.cargo/bin:$PATH" PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python verify.py
.venv/bin/python smoke.py
bash train.sh 400 >>run.log 2>&1
```

To pause at an update boundary, create HOLD in the F11 directory. To resume,
remove that marker and rerun only the last command. Keep the parent checkpoint
in place for its digest check. The trainer retains every 100th checkpoint
and the latest saved round.

## Fixed evaluation on the Studio

Run `bash experiments/terminal_10m/f11_mix/watch.sh` in a persistent session
from the repository root. It reuses downloaded checkpoints and complete
reports. The running 4090 trainer keeps every hundredth checkpoint. The
Studio polls for those files through R400, evaluates greedily on CPU, and
publishes a report by atomic rename. Look for a published round in the log.
A failed validation stops the watcher. Inspect the error before restarting.
Keep the simulator build and input contract fixed across this series.

R0 uses 704 games. Each following panel uses 512 games with fixed seeds
F11FIX000000 onward at each level. A0 gets 128, A5 gets 64 and A10 gets 256.
The remaining two levels receive 32 each. R100 covers A1/A2, R200 A3/A4,
R300 A6/A7 and R400 A8/A9. Use the intersection of completed seeds at each
level with R0. Counts of gains and losses describe changed outcomes on that
intersection. Do not pool levels or compare this panel directly with the
historical F10 Benchmark V1 seed stream. R0 runs the migrated F10 R400 policy
before its first update. Evaluation uses the Studio bridge and eight CPU
workers, with 16 games per worker batch. All raw per-seed results stay local
to the Studio and training host. The dashboard exposes only aggregates.

## Policy disagreement

Run `bash experiments/terminal_10m/f11_mix/watch_disagreement.sh` on the Studio
alongside the fixed evaluation watcher. It publishes the R35 aggregate and
waits for each completed local evaluation before scoring R100 through R400.
It uses three CPU workers. Only R0 drives the simulator. Both policies score
the same batches on the first 16 F11FIX starts at each of A0, A5 and A10.
The denominator counts decisions with multiple legal actions. The numerator
counts different greedy action indices. Aggregate counts pool decisions across
levels. The fraction of games with any disagreement is reported separately.
A changed action is not evidence of improved play.

The [R35 report](disagreement-35.json) is the reference for checking R0
replay consistency. Regenerate with the original local R35 checkpoint at
`target/f11_route/35.pt` and the Studio R0 files using
`PYTHONPATH=python .venv/bin/python experiments/terminal_10m/f11_mix/disagreement.py 35`.
The trace digest covers trajectory slot, phase, action count and R0 choice.

## Recent policy changes

On the Studio run `capture_policy.sh` and `watch_rolling.sh` from this directory
by path with Bash, using the repository root as the working directory. Use
separate persistent sessions so CPU evaluation cannot delay checkpoint copies.
The capture job verifies remote SHA-256 before accepting each local file under
`target/f11_eval/policy`. It starts at R75 and samples every ten rounds through
R395, plus R350, R390 and R400 for the final comparison. The rolling job
also uses the saved R35. It checks the original R0 trajectory digests and
caches only local choices for comparison. Only aggregate counts are published.
No replacement checkpoint is used for a missing lag.

Both comparison models score identical observations from R0 trajectories.
R85 compares with R75 and R35. R95 compares with R85 only because R45 is
unavailable. Both lags are regularly available from R125. R0 remains a
separate historical comparison. Low recent disagreement indicates stable
greedy choices on this panel, even if the action probabilities still move.

## Exploration and deck composition

Run `bash experiments/terminal_10m/f11_mix/watch_decks.sh` on the Studio from
the repository root alongside the evaluation watcher. Copy [rare.json](rare.json)
into the F11 runtime root for the dashboard. The fixed list contains cards
with at least 100 reward appearances and under 5% actual picks in normal
F10 R351–400 traffic (absolute 1151–1200). The live table pools per-candidate
probability sums before and after the exploration adjustment on the same
offers. Actual pick rates include sampling noise. Traffic logs combine levels.

The [R100 comparison](builds-100.json) and later panels replay F11FIX000000
through F11FIX000047 at A0, A5 and A10 for each checkpoint, including R0.
The probe checks all outcomes against the independent greedy panel. Reward
counts cover explicit picks, skips and card alternatives through each act,
excluding generic proceed actions. A run with no pick contributes zero to
the 48-start adoption count. Individual card denominators count resolved
offers containing the card, once per group. Deck metrics compare only seeds
reaching the same act's first boss in both versions, using permanent cards
from all sources. Counts of distinct low-frequency cards and the four
[co-occurrence rules](deck_summary.py) are descriptive proxies. They do not
measure execution quality or establish a causal effect of difficulty.
