# Historical script archive

These launchers and experiment artifacts were moved out of the active `scripts/`
workflow. Their original contents, including the HPO database and trial configs,
are preserved. `MANIFEST.json` records original paths and SHA-256 hashes.

This includes version-specific launchers, full-model campaigns, retired scans,
one-off diagnostics, dataset regeneration, and superseded reporting/pipeline
wrappers. Several use paths belonging to previous machines or users. They are
reference material; moving a file here does not repair it for execution.

The two `generate_pipeline_batch.slurm` copies were identical. Both are retained
here for provenance, while neither remains an active duplicate launcher.

No dataset, checkpoint, model weight, result directory, or interactive allocation
was removed by the script cleanup. Current commands are in [the active scripts guide](../README.md).
