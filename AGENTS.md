# Working together on MRC experiments

Before planning a run, read the [experiment registry](experiments/REGISTRY.md). It records
who owns a question, which runs already exist and where to find the results. The old
November task list in STATUS.md is historical.

## Reserve a run before using compute

1. Fetch the current board, even if you are coding on a different branch.

   ```sh
   git fetch origin
   git show origin/aldo/final-mrc:experiments/REGISTRY.md
   ```

   Keep one shared board on `aldo/final-mrc` until the team moves it to `main`.
   When the board moves, update this command and the link in the registry together.
2. Compare the **question and configuration** with active and completed runs. Check
   the checkpoint revision, data split, trainable layers, schedule, seeds, decoder
   and calibration protocol. A different notebook name alone is the same experiment.
   Reuse compatible logits or checkpoints. For replication, record the parent ID and
   exactly what changes.
3. Add one row to **Active work** on the shared board, using the next free experiment
   number or an existing ID with a distinct variant. List your branch, owner, planned
   seeds, kernel, and any shared files you intend to edit. Use WIB for timestamps.
   With permission to publish, commit just the reservation on the board branch and
   push normally. Keep implementation commits on your own branch.
4. Fetch again and verify the remote row before launching. A local edit is invisible
   to teammates. If a push is rejected, reread the board and resolve collisions before
   retrying. Never force-push the board. If you cannot publish the claim, identify it
   as pending and work on a local smoke test while coordination is unresolved.
5. Update the same row when a run starts, stalls or changes hands. Keep queued jobs
   reserved. Check the live Kaggle status before retrying a queued version. Leave
   running jobs and other owners' kernels alone. For a handoff include the last
   known job version, saved artifacts, blocker and next action. Confirm ownership
   before taking over a stale claim.
6. At completion, move the row to **Completed work** with a summary link and results.
   Keep failed or abandoned attempts with the reason and any reusable artifacts.
   Clear the reservation only after the outcome is visible on the board.

## Project conventions

- Read [CONTRACT.md](miscellaneous/docs/CONTRACT.md) and the later
  [decisions](miscellaneous/docs/decisions.md). Record any split or protocol change.
  Never evaluate on internal holdouts included in a full-data training run.
- Use an isolated `experiments/NN-name/` directory, private Kaggle kernels for training,
  and distinct output paths for each seed. Keep credentials, checkpoints, raw predictions
  and the unlabeled test file out of new Git commits. Keep test inference local.
- Put commands, model representation, selection rationale, negative results, scorer,
  calibration split and metrics in `summary.md`. Keep the board to one line per variant.
  In the personal activity log, group work by session with one finding per entry.
- No competition submissions. Generating or checking a local archive is separate from
  submitting it.
