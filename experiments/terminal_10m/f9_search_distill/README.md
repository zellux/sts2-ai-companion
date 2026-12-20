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

## Split collection on Mac Studio

For the split run, keep the WSL trainer running and **do not restart f9-collect**.
The WSL collector stopped after 463 complete shards at update 28. The remaining
561 IDs in `mac.ids` are 461, 463–467 and 469–1023. Each ID k covers the four
seeds F9DSTA followed by the six-digit suffix 4k through 4k+3. The Mac
uses the same isolated runtime sources, simulator crates, input contract and
parent weight. It runs spawned CPU workers. Floating point results may vary
by platform.

On each host the run directory is `target/f9_search_distill`. Keep the Mac
worktree and ignored runtime until training is complete. The Mac has two
disjoint lists, `low` below 512 and `high` from 512 onward. After checking
`tmux ls`, restart only missing sessions with unfinished work from the Mac
run directory. The staged mac.sh sets thread limits and runs mac.py using
the main checkout's virtual environment. The staged sync.py has the SSH
destination configured locally. The portable copy here reads F9_SSH_HOST.

```sh
tmux new-session -d -s f9-mac-low 'bash mac.sh low 6'
tmux new-session -d -s f9-mac-high 'bash mac.sh high 8'
tmux new-session -d -s f9-mac-sync '~/projects/sts2-ai-companion/.venv/bin/python -u sync.py >>sync.log 2>&1'
tail -f low.log high.log sync.log
```

Only use trusted shards over SSH. The WSL receiver checks ownership, SHA256,
gzip and sample alignment before linking the complete file into data without
overwriting existing shards. Identical retries are accepted. Mac sent markers
follow the remote acknowledgment. Check mac.received and train.log on WSL.
For a lost remote file, remove only its corresponding Mac sent marker before
resuming sync. Preserve all other data, the ownership manifest and latest.pt.

### Split dashboard

The 4090 dashboard change is in training checkout commit ea2470a.
The existing sts2-f5-web.service imports python/f9_search_dashboard.py and
reads python/f9_search_dashboard.html. Restore those two files from that
revision if needed after preserving newer edits. Reload only that user
service when updating Python. Verify /f9/ and /f9/state.json on port 8765.
The web process reads aggregate data only. It never unpickles samples.

For each fresh run use clean run directories, the matching mac.ids ownership
manifest on both hosts and the same low.log and high.log naming convention.
Copy mac_metrics.py alongside sync.py on Mac and export F9_SSH_HOST for the
portable script. Sync publishes generation times and aggregate records via
SSH on startup, periodically and at exit. To repair missing metrics without
sending any training data, run from the Mac run directory with the host set.

```sh
python3 -c 'import os,mac_metrics; print(mac_metrics.publish(os.environ["F9_SSH_HOST"]))'
```

mac.metrics.json is atomically replaced only for a matching ownership
manifest. The generation count includes reported Mac shards still in transit.
The training machine counts only published numbered gzip files, deduplicated
by ID. mac.received supplies pool sizes when detailed statistics are missing.
The dashboard shows coverage in that case and suppresses incomplete rates.
Completion uses epoch markers and the final checkpoint hard link. Remote
process liveness is unknown between reports. No Mac PID is inferred from WSL.
