#!/usr/bin/env bash
# Run every program from the repository root and compare its last line with RESULT: PASS.
cd "$(dirname "$0")" || exit 1
status=0
for f in code/figures/mean_width_by_distance.py code/examples/worked_examples.py code/exact_test/two_economy_programs.py code/sharp_bound/random_pairs.py code/sharp_bound/witnesses.py code/selection_design/selection_and_design.py code/two_firm/example.py code/two_firm/all_histories.py code/two_firm/distance_curves.py code/extensions/signed_width.py code/extensions/adjustment.py code/extensions/grid_audits.py code/extensions/clamp_and_sampling.py; do
    last=$(python3 -I -B "$f" | tail -1)
    echo "$f: $last"
    [ "$last" = "RESULT: PASS" ] || status=1
done
exit $status
