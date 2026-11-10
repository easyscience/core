# Orchestration brief: implement WP0-WP7 of `DESIGN-fast.md`

For the Claude Code session that runs the implementation. Authors: Mark
Sørensen, Claude. Date: 2026-11-10. You are the **orchestrator**: you
plan, dispatch, verify and keep the ledger. Subagents or you yourself
write code. This brief is the standing instruction; re-read it after any
context compaction.

## 1. Read first (in this order)

1. `/home/mark/Projects/CLAUDE.md` and `~/.claude/CLAUDE.md`. They
   override this brief wherever they restrict you.
2. `benchmarks/ADR-fast.md`: decisions, "Foundation" section
   (`ParameterArray` is architecture, not a speed-up).
3. `benchmarks/DESIGN-fast.md`: work packages, acceptance protocol
   (section 4), open interfaces (section 5), risks.
4. Evidence, only as a WP names it: `RESULTS.md`, `REPORT.md`,
   `AMDAHL.md`, `PLAN-test-*.md`, `AUDIT-REVIEW.md`.

**Reference checkout (read-only for you):**
`/home/mark/Projects/easyscience-core`, branch `faster-fitting`. The
prototype to port lives in `src/easyscience/_fast/` and
`tests/unit/fast/`; the harness in `benchmarks/harness/`. Port it; do
not rewrite from memory. Check first that the ADR, design and this brief
are committed there (`git status`); if not, stop and tell me.

## 2. Standing rules

- **Verify, never relay.** A subagent's "done/passing" is a claim. Check
  it yourself: `git diff`, the printed test output, the harness verdict.
  Say "unverified" where you cannot. Note every instruction a subagent
  did not follow.
- **Quote results as printed.** No paraphrase into something stronger.
- **`pixi run check` is NOT RUN (project rule).** Name it for me after
  each WP and wait; never work around it. Other verification (unit
  tests, equality gate, harness) is allowed.
- **Never commit, push, merge or delete branches without asking me.**
  Present the diff summary and the proposed message; I decide.
- **One considered pass.** No repeated run-fail-patch loops. If a check
  still fails after one fix, stop, report what you saw and where to
  look, and offer options.
- **Never fail silently.** Each WP names its failure path (raise or
  logged fallback); a test must exercise it.
- **Section 5 of `DESIGN-fast.md` is mine.** Native-model pattern
  declaration, SymPy optionality, name-generator location, engine
  exposure, J: ask me; do not choose.
- **Release-3.0:** before changing anything under `variable/` or
  `global_object/`, list which files the 3.0 rewrite touches and ask.
  (`Parameter(value, *, ...)` drops `name`; our `name=` usages and tests
  will break.)
- **Evidence labels:** every number you report says its source (file or
  command output) and whether it was measured here or copied.
- **Timings are not final.** Local numbers are for catching regressions
  only. WP6 on the benchmarking machine decides.
- Keep explanations short and plain.

## 3. Skills to use

| when                                                                                          | skill                                                                                          |
| --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| start: isolated workspaces                                                                    | `superpowers:using-git-worktrees`                                                              |
| plan each WP (or wave)                                                                        | `superpowers:writing-plans`                                                                    |
| independent WPs at the same time                                                              | `superpowers:dispatching-parallel-agents`                                                      |
| execute a plan with a fresh agent per task, review between tasks                              | `superpowers:subagent-driven-development`                                                      |
| execute a plan inline (small WPs, WP0, WP5)                                                   | `superpowers:executing-plans`                                                                  |
| every code change                                                                             | `superpowers:test-driven-development`                                                          |
| any numerical, Scipp or EasyScience code (required by `~/.claude/rules/scientific-python.md`) | `scipp-easyscience-expert`                                                                     |
| a test or gate fails unexpectedly                                                             | `superpowers:systematic-debugging`                                                             |
| before saying a WP is done                                                                    | `superpowers:verification-before-completion`                                                   |
| after each WP                                                                                 | `superpowers:requesting-code-review`; act on findings with `superpowers:receiving-code-review` |
| optional, to keep diffs small                                                                 | `ponytail:ponytail`                                                                            |

Not used: `superpowers:finishing-a-development-branch` (I do not want
it), `ready-gate` (disabled), `feature-dev` (design is done). Subagent
types: `general-purpose` for implementation; `feature-dev:code-reviewer`
for review; `code-simplifier:code-simplifier` only on request.

## 4. Branches and workspaces

- Integration branch **`fast`** off `develop`, in worktree
  `../easyscience-core-fast`. Per-WP branches `fast/wp<N>-<slug>`, each
  in its own worktree off `fast`.
- Merge a WP into `fast` only after its gate (section 6) and my
  approval; merge in dependency order.
- The ledger lives in the reference checkout at
  `benchmarks/IMPL-LEDGER.md` (uncommitted until I say), so the new
  branch carries code and tests only.

## 5. Waves and dependencies

```
Wave 0: WP0 (correctness)           WP7 (ParameterArray, foundation)
Wave 1: WP1 (X+C)    WP2 (native protocol)    WP5 (names E)      parallel, separate worktrees
Wave 2: WP3 (pattern declaration)  ->  WP4 (scipy + K)           sequential
Wave 3: WP6 (measurement on the benchmarking machine)            mine, not local
```

**Step 0 before anything else (ask me, do not assume):** which WPs read
`ParameterArray`. If WP2-WP4 depend on WP7, it moves to the start of
Wave 0 and they depend on it. Update this section with my answer. Also
ask: is WP1/WP2 file overlap acceptable in parallel, or should I
serialise them? (Both live in `_fast/`; expect merge conflicts in shared
modules.)

Do not start a wave until the previous wave's WPs pass the gate in
section 6 and I have approved their merge.

## 6. Per-WP loop

1. **Plan** (`writing-plans`): inputs = the WP's row in `DESIGN-fast.md`
   plus the prototype files; output = a task list with the tests first.
   Show me the plan; wait for approval.
2. **Implement** (`test-driven-development`,
   `scipp-easyscience-expert`), by subagents or yourself. A subagent
   prompt is self-contained: WP row quoted, files to port, acceptance
   criteria, rules from section 2, what to report (diff, test output,
   anything it could not do). Parallel agents never edit the same files.
3. **Verify yourself**, in this order, and record each as printed: a.
   unit tests of the WP and the existing suite (`pixi run unit-tests` or
   the project's equivalent; if unsure of the command, ask); b. the
   equality gate against `develop` with `benchmarks/harness/compare.py`
   where the WP has one (section 4 of `DESIGN-fast.md`); c. the measured
   criterion in the WP row, as a local regression check only; d. the
   failure path test.
4. **Review** (`requesting-code-review`, a `feature-dev:code-reviewer`
   agent with correctness, silent failure and project conventions as
   focus). Report findings ranked; I choose what to fix.
5. **Name `pixi run check`** for me. Wait.
6. **Ledger entry**, then ask me to approve the commit and the merge
   into `fast`.

## 7. The ledger (`benchmarks/IMPL-LEDGER.md`)

Update it after every step; this is how you stay on top of everything.
One table plus a log:

| WP | status (planned / in progress / blocked / verified / merged) |
branch | tests (as printed) | equality gate | measured vs criterion |
review | `pixi run check` | open questions |

The log is append-only: date, what ran, exact output summary, anything
unverified, any instruction a subagent skipped. Start each session by
reading it.

## 8. Stop and ask me when

- an equality gate fails, or a measured criterion is missed beyond the
  A/A band (0.94-1.08);
- a section 5 decision is needed, or the WP touches `variable/` or
  `global_object/`;
- a subagent's result contradicts what you verify;
- a WP needs something not in `DESIGN-fast.md` (new dependency, API
  change, scope growth);
- the plan changes the wave order;
- WP6: say clearly that it needs the benchmarking machine; give me the
  exact command (`benchmarks/run_all.py` plan) and wait for the results.

## 9. Not established (carry into the ledger, do not hide)

K with E/C/batched model; the model share after K; exact-variance cost
per fit; Tests I and G2; `test_dream_g2` flakiness; `pixi run check`;
which WPs consume `ParameterArray` (step 0).

## 10. Done means

Every WP `verified` and approved by me, each with printed test output,
gate result, review and a named `pixi run check`; WP6 results from the
benchmarking machine recorded; open items listed. Do not declare the
programme finished earlier, and do not start branch-finishing.
