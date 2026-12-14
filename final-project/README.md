# Knowing When to Back Up — CS180 final project website

Static, dependency-free site. Extract the ZIP and open `index.html`, or run `python3 -m http.server 8000` in this folder and visit http://localhost:8000.

## Publish on GitHub Pages

The recommended destination is the `final-project/` subdirectory of the existing `raymondchbeir/cs180` repository, preserving all earlier coursework. If Pages is already configured to publish `main` from the repository root, the expected URL is `https://raymondchbeir.github.io/cs180/final-project/`.

From a terminal on your Mac, after downloading the ZIP to Downloads:

```bash
cd ~/Downloads
unzip -o cs180-final-site-v3.zip
# In a fresh directory, clone the existing public coursework repository:
git clone https://github.com/raymondchbeir/cs180.git cs180-publish
cd cs180-publish
mkdir -p final-project
cp -R ~/Downloads/cs180-final-site-v3/. final-project/
git add final-project
git commit -m "Publish diffusion sampling final project"
git push origin main
```

If Pages is not enabled, open the repository's Settings > Pages and select Deploy from a branch > main > / (root), then Save. If Pages uses a different source folder or workflow, place the project under that publishing source instead. Confirm the URL after deployment. Do not publish the anonymous preprint or associate its author identities publicly if that conflicts with a double-blind review or team policy; remove the PDF and its two links if necessary. The repository link is the team repository and may require access. The team name spellings use the presentation's first-name credits; update them if desired.

## Contents
- `index.html`: responsive project page, interactive FID chart, model filter/sort, theoretical calculator
- `assets/report.pdf`: supplied final report (unchanged)
- `assets/*.png`: original figures cropped from the report, not synthetic results
- `assets/*.csv`: transcribed values from report Tables 2 and 3 used in the interactive charts

The final paper is the source of truth; the previous presentation describes preliminary results, not the final protocol. The theoretical calculator predicts KL gain, not FID. All computation happens client-side. No external scripts, fonts, or dependencies.

## Interactive trajectory lab (v2)

The viewer is populated with eight genuine visualization runs from the Mac MPS exporter. None of the eight initial trajectories was rejected by the movement rule; seed 200001 was rejected by the random control. It accepts additional actual recorded traces.
To generate fresh visual examples with the public raw checkpoint, run inside
your existing diffusion Python environment (or install torch, diffusers,
numpy, Pillow, huggingface_hub and safetensors in a separate environment):

```bash
python tools/export_trajectories.py --examples 8 --calibration 64 --batch-size 8
```

This uses Diffusers rather than the team's exact implementation; its visual
examples are explicitly labeled separately from the final benchmark. For exact
reproduction instrument the team repository using `tools/TRACE_FORMAT.md`.
The exporter writes both `assets/trajectory-data.js` (automatically loaded on
the site) and `assets/trajectories.json` (manual import). Use `--examples 2
--calibration 16 --batch-size 4` for a quick smoke run. A larger calibration
set such as 1000 is preferable for matching the report's protocol. No FID is
calculated for these illustrative traces. Optional `--ema` requires a local
Diffusers-format pipeline.

## Original inpainting laboratory (v4)

From your existing clone, create a separate worktree so that the main branch and
local changes stay untouched. Run with the already installed `.venv-visuals`:

```bash
cd ~/correctiondiffusion
mkdir -p website-work
# Only run this if website-work/dennis-src does not exist:
git worktree add --detach website-work/dennis-src origin/dennis/inpainting
source .venv-visuals/bin/activate
python website-work/cs180-final-site-v4/tools/export_inpainting.py \
  --repo website-work/dennis-src --out website-work/cs180-final-site-v4/assets \
  --device mps --examples 4 --batch-size 4
```

The exporter instruments the exact archived RePaint source in memory, without
editing its files, adding model evaluations or consuming random draws. It records
four methods (full, random quarter, seam quarter, oracle quarter) with both box and
stroke masks, 95 actual NFE and 12 jumps per method at the default 100-call cap.
The oracle is explicitly labeled as an upper bound. It saves both JSON and the
script automatically loaded by the website; the original galleries remain visible
without recordings. The newer paper's moment network is not in the supplied
archive and is not represented as a recorded method.
