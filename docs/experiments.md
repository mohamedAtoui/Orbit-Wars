# Experiment protocol

`configs/multiseed.json` freezes three policy training seeds, three attack onsets,
five clean detector-training missions, five threshold-calibration missions, and
five evaluation missions. This is an initial grid, not completed evidence.
Larger mission sets are needed for narrow uncertainty intervals.

Run `orbit_wars.campaign` without `--execute` to validate and print the plan.
`--execute` starts local PPO training and simulator evaluation; it never calls
Modal. Each policy has a separate directory. Existing output directories are
refused to prevent results from being silently mixed.

The campaign saves its full config and machine/package/source provenance before
training. Each policy retains PPO settings, observation layout, checkpoint hash,
per-mission clean/attacked outcomes, and detector results for every onset.
Detection thresholds use only calibration missions. Clean false-alarm performance
uses separate evaluation missions, paired to attack evaluation seeds. The
pipeline rejects overlaps between training, calibration, and evaluation.

Policy training seeds and mission reset seeds answer different questions.
Report policy-level variation separately; adding mission episodes to one policy
does not establish robustness to training seed. Onsets are absolute simulated
seconds, not macro-action steps. Scores remain paired to the same clean mission
seeds, and detector fitting never sees attacked telemetry.

The historical `results/ppo/` and `results/heuristic/` JSON/plots are retained
unchanged. They do not contain complete training provenance and their
`clean_alarms_per_hour` values use calibration missions. Do not merge those
numbers with results produced by the corrected pipeline. The new campaign has
not been trained or evaluated in this cleanup; no synthetic data is reported as
satellite evidence.
