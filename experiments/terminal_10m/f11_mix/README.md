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
