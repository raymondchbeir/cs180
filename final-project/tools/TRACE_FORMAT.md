# Exporting the team's exact results

`assets/trajectory-data.js` is a static dataset, loaded offline without a server.
The viewer also accepts the equivalent `trajectories.json` via its import control.
Use the exact team sampler for the final artifact if available. The optional
standalone script uses Diffusers and is labeled as a fresh visualization run,
not the paper's experiment.

The exporter accepts `examples = [{"seed": 200000, "label": "Seed 200000", "methods": [{"label": "20-step raw", "description": "...", "frames": [...]}]}]`.
Each frame must contain:
- `nfe`: cumulative evaluations (never reset on an abandoned attempt)
- `t`: actual diffusion timestep (e.g. 999, 52, 0)
- `attempt`: 1-based attempt number
- `clean`: base64 PNG data URI for the actual clean estimate (or final output)
- `state`: optional base64 PNG for actual noisy state
- `movement`: optional raw movement scalar; omit if not available
- `threshold`: optional actual calibrated cutoff
- `event`: optional descriptive text (e.g. KEEP, ABANDON, final output)

Import `encode` and `write_dataset` from `export_trajectories.py`, call
`encode(tensor[0])` on CHW tensors in [-1,1], and pass `examples` to
`write_dataset(examples, provenance, out_dir)`. For non-RGB models convert to RGB.
Keep the same initial noise across methods; include a new random seed only for
an actual restart. Record the decision before discarding the attempt. Do not
synthesize intermediate frames from final images or include ground-truth images
as unconditional generation targets. Use seed pairs selected before viewing,
or clearly label any cherry-picked illustration.
