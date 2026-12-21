# Cook–Antotate repository cleanup plan

The inspected checkout snapshot contains 17 worktrees and 66 local and remote-tracking refs. The [artifact inventory](artifact_inventory.json) records all those refs, worktree paths relative to the primary checkout, and the 26 Cook–Antotate checkpoint commits. GitHub branch heads were queried independently with `git ls-remote` on the fork and upstream. Assignment below uses path history, ancestry, upstream PR lineage and actual file ownership.

| Branch or ref | Worktree | Starting tip and tracking | Relevant local state | Disposition |
|---|---|---|---|---|
| `benchmark/cook-antotate-case-study` | `benchmark/integration_worktrees/cook_antotate` | `0567e46`, same as `origin/benchmark/cook-antotate-case-study`, 0 ahead and 0 behind at start | No tracked edits at start. Five pre-existing untracked case files and private ignored outputs were archived. | Retain branch as canonical. Retain working checkout through manuscript work. |
| `origin/benchmark/cook-antotate-case-study` | None | `0567e46` at start, independently confirmed on fork | All 26 checkpoint commits at the starting tip. | Retain as canonical GitHub branch. |
| `fix/reg-001-ssx-filtering` | `benchmark/integration_worktrees/reg001_integration` | `2764143`, pushed to `origin/fix/reg-001-ssx-filtering` and an ancestor of upstream PR #28 merge | No tracked or ordinary untracked edits in the read-only status. Native caches or ignored files in this production checkout were outside the case cleanup inventory. | Retain in the production workstream. The exact upstream tree is preserved in `ba90664`. |
| `feature/phase3d-retrieval-enrichment` | `benchmark/integration_worktrees/phase3d_enrichment` | `47086c7`, pushed to `origin/feature/phase3d-retrieval-enrichment` | No tracked or ordinary untracked edits reported. It has shared Phase 3D caches and audit dependencies. One commit is unique relative to the case branch, in the production lineage. | Retain as shared Phase 3D history outside cleanup scope. |
| `benchmark/phase3d/query_representation` | `benchmark/integration_worktrees/phase3d_query_representation` | `b46a0a4`, recorded fork tracking ref is gone, confirmed in live branch list | No tracked or ordinary untracked edits reported. Three commits are unique relative to the case branch. They concern shared Phase 3D query research and training, outside case-study ownership. | Requires further investigation by the Phase 3D owner before any removal. |
| `benchmark/phase3-metabolm-work` | Primary checkout | `05118d3`, no tracking branch | Contains unrelated tracked and untracked work. It also holds the local Cook input directory, the existing aaaim environment and shared weight caches. | Retain. Shared dependencies only. |

Upstream `main` is a production branch. PR #28's merge `ba906649e201096bbad6a9b5ab0d7b581af847ec` has the same tree as the approved PR head. Eight commits reachable from the REG-001 branch are absent by commit identity from the case branch, including upstream and unrelated work. The approved filter changes were already applied narrowly in case commit `10aadd6`. None of those eight commits owns an unpreserved Cook checkpoint. No commit introducing files under either Cook–Antotate project path is unique to another inspected ref. No merge or cherry-pick was required.

Other listed refs and worktrees include manuscript analyses, May–Sershen, Phase 3E, production feature development and historical benchmark phases. They are outside this case-study cleanup plan even when they share ancestry or contain protected resources.

## Proposed cleanup after separate approval

The dedicated Cook–Antotate worktree is the removal candidate. Before approving removal, verify the publication commit against GitHub, check the private archive, test restoration in a supported checkout, and confirm preservation of local files. Retain any ignored or untracked files Git reports.

The owner waived the second private copy after the primary archive passed checksum verification. The relocated copy reproduced published evaluation results. Historical entry points still fail their path, inventory or branch checks, and several ignored directories could not be enumerated. The archival tag and removal remain pending. Both the dedicated worktree and the detached restoration checkout are retained. [Archival verification](FINAL_ARCHIVAL_VERIFICATION.md)

From the primary checkout, verify the exact worktree and remote tip first:

```powershell
git worktree list --porcelain
git -C benchmark/integration_worktrees/cook_antotate status --short --ignored
git ls-remote --heads origin refs/heads/benchmark/cook-antotate-case-study
```

Once the preconditions and separate approval are satisfied, the proposed removal command is:

```powershell
git worktree remove benchmark/integration_worktrees/cook_antotate
```

Git may refuse while local files remain. Treat a refusal as a new inventory finding and stop for review. The canonical branch and archive remain independent of the disposable worktree. No deletion, force push, branch reset, or worktree removal was performed.
