# F9 A search distillation

Use the WSL training checkout at a3292e5 with the private simulator and F8 v3
`target/terminal_10m_f8/tier-120.pt` (SHA256
`941c2cdd25d6d3d11d49af80194d43e6f22b3e4296e11175cd8a4828c3354a89`).
Stage once on a fresh checkout with `bash experiments/terminal_10m/f9_search_distill/stage.sh`.
The isolated bridge adds the boss_switch combat determinization hook. Both processes
run the registry preflight. The collector checks each encoded decision.

Start or resume only missing sessions from the project root.

```sh
cd target/f9_search_distill
tmux new-session -d -s f9-collect 'bash start.sh collect'
tmux new-session -d -s f9-train 'bash start.sh train'
tail -f collect.log train.log
```

Keep the trusted local data directory and latest.pt together. The collector skips
atomically completed shards. The trainer restores AdamW and weights, replays
the deterministic batch order up to the saved update, then continues. On a
collector error inspect collect.log and input-errors before restarting. The
trainer waits for the next shard in numerical order.

F9DSTA000000 through F9DSTA004095 use Ironclad A0 Overgrowth. Even seeds follow
F8, odd seeds follow search during the Act 3 Boss. Four paired worlds compare
the top two actions through eight moves including the root. As in boss_switch,
determinization may shuffle known top cards. The frozen victory head scores
unfinished leaves. Each pass consumes full groups of 128 corrections once,
dropping the incomplete tail. The first pass streams shards in order, then two
shuffled passes finish the run. Each step adds 128 unchanged boss and 256
other decisions for KL retention. Only the final transformer block and policy
head change. No evaluation or live policy update runs here.
