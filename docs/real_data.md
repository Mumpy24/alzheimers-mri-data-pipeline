# Running admri on real scans (OASIS-2)

The demo in the README uses a synthetic cohort so that it runs anywhere in seconds. This guide
shows how to run the same pipeline on real longitudinal MRI from
[OASIS-2](https://sites.wustl.edu/oasisbrains/home/oasis-2), a public Alzheimer's cohort of
150 older adults scanned on two or more visits at least a year apart (373 sessions in total).

> **Status.** The `admri oasis2` converter is tested in CI against a small fake archive that
> copies the OASIS-2 folder layout and spreadsheet columns. It has not yet been run on the real
> download here, so the folder names, column names and timings below come from the OASIS
> documentation and should be checked on first use. Please open an issue if anything differs.

## 1. Get access and download

OASIS data are free, but you must accept the OASIS Data Use Agreement before downloading.
No OASIS data are included in this repository, and `.gitignore` keeps NIfTI files and `data/`
out of git.

1. Request access from the [OASIS website](https://sites.wustl.edu/oasisbrains/home/access/).
2. From the [OASIS-2 page](https://sites.wustl.edu/oasisbrains/home/oasis-2), download:
   - `OAS2_RAW_PART1.tar.gz` (about 10 GB). For a small first run this part alone is enough.
   - `OAS2_RAW_PART2.tar.gz` (about 8 GB), only if you want the whole cohort.
   - The longitudinal demographics spreadsheet (`.xlsx`).
3. Save the spreadsheet as CSV (for example from Excel or LibreOffice: *Save As → CSV*), or:

   ```bash
   pip install pandas openpyxl
   python -c "import pandas as pd; pd.read_excel('oasis_longitudinal_demographics.xlsx').to_csv('data/oasis_longitudinal.csv', index=False)"
   ```

   The converter needs the columns `Subject ID`, `MRI ID`, `Group`, `Visit`, `MR Delay` and
   `CDR`, and also copies `M/F` and `Age` when present.

4. Extract the archive under `data/`:

   ```bash
   mkdir -p data/oasis2_raw
   tar -xzf OAS2_RAW_PART1.tar.gz -C data/oasis2_raw
   ```

   Each session becomes a folder such as `OAS2_0001_MR1/RAW/` holding three or four repeated
   T1-weighted scans (`mpr-1` … `mpr-4`). The converter searches the whole folder, so it does
   not matter how deeply the archive nests them.

## 2. Convert a few subjects to BIDS

```bash
pip install -e ".[register]"   # adds ANTsPy for registration

# Two subjects from each OASIS group (Nondemented, Demented, Converted) = 6 subjects
admri -v oasis2 data/oasis2_raw data/oasis_longitudinal.csv data/oasis2_bids --per-group 2

# Or name subjects explicitly
admri oasis2 data/oasis2_raw data/oasis_longitudinal.csv data/oasis2_bids \
    --subjects OAS2_0001 OAS2_0002 OAS2_0004 --overwrite
```

What the converter does for each subject:

| Step | Detail |
|---|---|
| Pick one scan per visit | `mpr-1` by default (`--run 2` for another repeat). Subjects with fewer than two visits on disk are skipped with a warning, since they give no pairs. |
| Convert format | Analyze/NIfTI-pair `.hdr`/`.img` → `.nii.gz`, written to `sub-OAS20001/ses-01/anat/sub-OAS20001_ses-01_T1w.nii.gz`. The OASIS visit number becomes the session label, so a missing visit leaves a gap instead of renumbering. |
| Timing | `MR Delay` (days since the first visit) → `days_since_baseline` in `*_sessions.tsv`. |
| Diagnosis | Per-visit CDR → `diagnosis`: 0 → `CN`, 0.5 → `MCI`, 1 or more → `AD`. The OASIS `Group` is kept as `oasis_group` in `participants.tsv`. |
| Registration | Every follow-up is rigidly registered to the subject's baseline scan with ANTsPy, so all of a subject's scans share one voxel grid. |

**Why registration is not optional.** Raw OASIS-2 scans are not aligned between visits, and
Analyze headers carry no scanner position, so every scan gets the same default affine.
`admri`'s affine check would therefore pass on scans that are not actually aligned, and
the Δ-images would show head position rather than atrophy. `--no-register` exists only to
test the file layout quickly.

## 3. Build and audit the dataset

```bash
admri -v run data/oasis2_bids data/oasis2_out --workers 4 --config configs/default.toml
admri audit data/oasis2_out
```

Then open `data/oasis2_out/report.md` for QC results and exclusions, and view any
`deltas/*/…_delta.nii.gz` in a NIfTI viewer (for example ITK-SNAP or FSLeyes). In subjects who
progress, enlarging ventricles should show as a ring of change around the ventricles.

Expectations for a 6-subject run (estimates, not measured yet):

- About 14 scans and 8 pairs, since OASIS-2 subjects have two to five visits.
- Converting and registering should take a few minutes on a laptop, mostly in ANTs.
- With only six subjects, the 70/15/15 split puts one subject in each of val and test. That is
  fine for checking the pipeline end to end, but not for training. Use `--per-group 20` or the
  whole cohort for anything you want to evaluate.

## Known limitations on real data

These are the same gaps listed in the README roadmap, and they matter more on real scans:

- **No skull-stripping or bias-field correction.** Δ-images include changes in scalp and
  intensity inhomogeneity, not just brain tissue. Adding N4 correction and a brain mask is the
  natural next step (ANTsPy provides both).
- **Rigid registration only.** Rigid alignment within one person is the standard choice for
  measuring change over time, but it does not put different subjects in a common space. For
  group-level models, add an affine or non-linear step to a template such as MNI152.
- **CDR is not a diagnosis.** Mapping CDR 0.5 to MCI is a common approximation. OASIS-2 does not
  report MCI, and some CDR 0.5 participants already meet criteria for very mild Alzheimer's
  dementia. Treat the `converter` label as "CDR got worse", not as a clinical conversion.
- **One scan per visit.** OASIS-2 provides three or four repeats per visit; averaging them would
  raise SNR. The converter uses a single repeat to keep things simple.

## Using your own scans

Any dataset works if it is in the layout described in [`src/admri/bids.py`](../src/admri/bids.py):

```text
participants.tsv                         # participant_id, diagnosis (CN/MCI/AD), ...
sub-<id>/sub-<id>_sessions.tsv           # session_id, days_since_baseline, diagnosis
sub-<id>/ses-<n>/anat/sub-<id>_ses-<n>_T1w.nii.gz
```

Convert DICOM with [dcm2niix](https://github.com/rordenlab/dcm2niix), and register each
subject's follow-ups to their baseline before running `admri`, for the reason above.
For example, with ANTsPy:

```python
import ants

fixed = ants.image_read("sub-01_ses-01_T1w.nii.gz")
moving = ants.image_read("sub-01_ses-02_T1w_raw.nii.gz")
reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="Rigid")
ants.image_write(reg["warpedmovout"], "sub-01_ses-02_T1w.nii.gz")
```
