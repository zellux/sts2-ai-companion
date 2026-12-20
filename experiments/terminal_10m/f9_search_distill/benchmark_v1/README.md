# F8 R120 and F9 A S186 on Ironclad Benchmark V1

The paired comparison uses the main checkout at 33d67b7 and its private
Benchmark V1 corpus. Both checkpoints use the original grouping of eight
Ironclad A0 Overgrowth seeds per batch, greedy CPU FP32 and no search. F9 A
is the third pass over one generation of F8 search labels. Its saved
policy uses the parent v3 architecture, five value heads and the same
input contract. The checkpoint digest identifies the evaluated student.

## Reproduction

Keep the main checkout under ~/projects/sts2-ai-companion with the pinned
target/compare363 runtime and its original additional/config.json,
target/bench-tactical and target/benchmark_v1. Use the same Mac virtual
environment. Place the parent and student in target/terminal_10m_f8/tier-120.pt
and target/f9_search_distill/epoch-3.pt in the evaluation worktree. Use a new
directory alongside these two directories, with one private scores directory
for each exact combination of models, runtime, code and corpus.

Run the following from the worktree root. The launcher writes separate
panel logs. Inspect them before aggregation. The A and DEF jobs resume from
complete atomic batches or source seeds. Skip BC when those outputs are
already complete.

```sh
set -e
D=experiments/terminal_10m/f9_search_distill/benchmark_v1
mkdir target/f9_v1_replay
cp "$D"/{prepare.py,launch.sh,audit.py,verify.py} target/f9_v1_replay/
cd target/f9_v1_replay
P="$HOME/projects/sts2-ai-companion/.venv/bin/python"
"$P" prepare.py
bash launch.sh A 10 & a=$!
bash launch.sh DEF 4 & d=$!
bash launch.sh BC 1 & b=$!
wait "$a"
wait "$d"
wait "$b"
"$P" aggregate.py
"$P" verify.py
```

prepare.py verifies both upstream script hashes before adapting their cohort
and file paths. It adds a strict F9 A weight loader and captures natural
final encounters. It preserves the upstream prediction and grading functions.
The aggregate script uses the V1 source-cluster bootstrap with 5,000 draws
and seed 36352. A uses only seeds completed by both candidates, C resamples
puzzles, and D–F cluster roots by source. Intervals are pointwise. The
historic six-way comparison has a different intersection. B includes
preference probes with no binary success definition. The E and F outcomes
are frozen F6 R87 continuations. They do not measure the candidates' own
future play. E ties and inconclusive non-ties are reported separately.

The seed audit compares the F8 phase's F6HUD offsets [293376, 354816) and
all F9DSTA offsets [0, 4096) with A and the D–F prefixes. This does not
establish observation-level independence from every ancestor. B includes
historical controls by design. The suite has also been used for previous
model comparisons. Keep raw scores and the generated evaluation runtime
under ignored target directories. The original isolated run is in target/f9_v1.

See the [Chinese results brief](brief.zh.txt) and [full metrics](comparison.json).
The paired interval for the full-run difference spans zero. Both candidates
hit the step limit on the same two seeds. All 2,000 fixed D states matched.
Only the expected visible-field refreshes occurred in E (200) and F (46).
