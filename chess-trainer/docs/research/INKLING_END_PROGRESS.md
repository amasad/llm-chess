# Learning progress rather than piece safety: confirmation protocol

This is a follow-up after **two failed** tests. The original transfer failed
to mate at all. The seven-ply experiment lost to native on queens and barely
beat shuffled labels on rooks. Those results and the frozen edits stay on
record. The first two starting packs are now development data.

## Choice made on development data

The primary edit reduced bare-kings draws but often repeated. In the search
player, the rules already distinguish mate and stalemate; a capturable piece
inside the horizon leads to a bare-kings draw. Fitting those examples again
spends much of a linear readout on avoiding catastrophic losses rather than
making progress among the remaining wins.

On the second pack I explored six targets (linear, log and squared distance,
two edge/king-distance recipes and king proximity), three ridge multipliers
(.001, .1, 10), and four search depths. Those comparisons are **not** fresh
evidence. I also inspected conservative all-tie mate certificates at seven
plies. Freeze one recipe for both pieces:

* Keep only positive distances from the **other** piece. Fit `-log(d + 2)`
  with the original .001 ridge multiplier. No draw labels, no checkmates,
  no feature selection, no training the transformer. As before the two BF16
  output rows are `w` and `-w`. Evaluate all arms by float32 matrix product,
  round to BF16, apply the original softcap and subtract. These are CPU
  replays on the actual final features, not a new hosted model.
* Test **five plies** (two full replies after the candidate) in both domains.
  Seven plies is sensitivity only. Also measure the edit alone. One fixed
  depth per comparison for every arm. Use the native rows, a zero-value
  player, the prior geometry rule, three isotropic matched-change controls
  and three independent permutations **within** the retained labels. Fixed
  RNG seed 17127 for fitting on queens, 17128 on rooks. Never select a sham.
* New opponent tie rule: among equally good tablebase answers, play the
  **last** UCI move, rather than the first. An exact draw still comes first.
  Use 256 new starting positions per piece at distance ≥9. Exclude even
  rotations/reflections of any White-to-move state in the two earlier sets of
  recorded games. Sample uniformly without replacement (seed 4152028, Q then
  R) and randomly orient each board. Later lines may converge. Report paired
  results per material; require +10 points and p < .05/16 against native,
  constant, each random edit and each permutation at five plies. Report the
  geometry rule separately, not as an untrained transformer. Do not pool.
* Check the policy independently of that opponent: for **every** legal
  strong-to-move symmetry class with distance ≥9, certify a win only if
  **all** top-scoring moves force mate within 32 White moves against **every**
  reply, even breaking ties adversarially. This is a conservative proof for
  the fixed weights and depth, not a training or search input. No sampling
  interval or p-value on an exhaustive count. Compute it after freezing, not
  to choose a model. Report the seven-ply certificates as exploratory.

This tests a specialist value readout, with legal lookahead. Same-square
configurations with the other piece are in the training domain. No claim of
unseen geometry, completely independent game trajectories, ordinary play,
deployment, or a rating improvement.
