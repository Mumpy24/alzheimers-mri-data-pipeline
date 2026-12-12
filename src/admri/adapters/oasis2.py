"""Convert a subset of OASIS-2 (longitudinal) into the BIDS layout ``admri`` reads.

OASIS-2 ships each MR session as a folder such as ``OAS2_0001_MR1/RAW/`` holding
3-4 repeated T1-weighted MPRAGE acquisitions (``mpr-1`` ... ``mpr-4``) in
Analyze/NIfTI-pair format, plus a demographics spreadsheet with one row per
session (``Subject ID``, ``MRI ID``, ``Visit``, ``MR Delay``, ``CDR``, ...).

What this adapter does, per subject:

1. Picks one acquisition per session (``mpr-1`` by default).
2. Maps the session's Clinical Dementia Rating to a diagnosis label
   (see :func:`cdr_to_diagnosis`) and ``MR Delay`` to ``days_since_baseline``.
3. Rigidly registers every follow-up scan to the subject's baseline scan with
   ANTsPy, so all of a subject's scans share one voxel grid. Raw OASIS-2 scans
   are **not** co-registered, and Analyze headers carry no position
   information, so without this step ``admri``'s affine check would pass on
   scans that are not actually aligned and the delta images would be
   meaningless. ``register=False`` exists only to test the file layout.

OASIS data are free to use but you must accept the OASIS Data Use Agreement
before downloading; no OASIS data are redistributed with this repository.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

SCAN_SUFFIXES = (".nifti.hdr", ".hdr", ".nii.gz", ".nii", ".img")


@dataclass(frozen=True)
class OasisSession:
    subject_id: str  # e.g. OAS2_0001
    mri_id: str  # e.g. OAS2_0001_MR1
    visit: int
    days: float
    cdr: float | None
    group: str  # Nondemented | Demented | Converted
    sex: str | None
    age: str | None

    @property
    def bids_subject(self) -> str:
        return "sub-" + self.subject_id.replace("_", "")

    @property
    def bids_session(self) -> str:
        return f"ses-{self.visit:02d}"


def cdr_to_diagnosis(cdr: float | None) -> str | None:
    """Map a Clinical Dementia Rating to admri's CN / MCI / AD labels.

    CDR 0 is "no dementia" and CDR >= 1 is at least mild dementia. CDR 0.5
    ("very mild") is mapped to MCI. That is a common approximation, not a
    clinical MCI diagnosis: OASIS-2 does not report MCI, and some CDR 0.5
    participants already meet criteria for very mild Alzheimer's dementia.
    """
    if cdr is None:
        return None
    if cdr == 0:
        return "CN"
    if cdr == 0.5:
        return "MCI"
    return "AD"


def _num(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    return float(value)


def read_demographics(path: str | Path) -> list[OasisSession]:
    """Read the OASIS-2 longitudinal demographics table (CSV export)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No rows in {path}")
    required = {"Subject ID", "MRI ID", "Visit", "MR Delay", "CDR", "Group"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return [
        OasisSession(
            subject_id=r["Subject ID"].strip(),
            mri_id=r["MRI ID"].strip(),
            visit=int(float(r["Visit"])),
            days=float(r["MR Delay"]),
            cdr=_num(r["CDR"]),
            group=r["Group"].strip(),
            sex=(r.get("M/F") or "").strip() or None,
            age=(r.get("Age") or "").strip() or None,
        )
        for r in rows
    ]


def select_subjects(
    sessions: Iterable[OasisSession],
    subjects: Sequence[str] | None = None,
    per_group: int | None = None,
) -> list[str]:
    """Choose subject IDs: an explicit list, or the first ``per_group`` per Group.

    Only subjects with two or more sessions are eligible, since a single scan
    produces no delta pair.
    """
    by_subject: dict[str, list[OasisSession]] = {}
    for s in sessions:
        by_subject.setdefault(s.subject_id, []).append(s)
    eligible = sorted(sid for sid, ss in by_subject.items() if len(ss) >= 2)
    if subjects:
        unknown = sorted(set(subjects) - set(eligible))
        if unknown:
            raise ValueError(f"Not in demographics or fewer than 2 sessions: {unknown}")
        return sorted(subjects)
    if per_group is None:
        return eligible
    chosen: list[str] = []
    counts: dict[str, int] = {}
    for sid in eligible:
        group = by_subject[sid][0].group
        if counts.get(group, 0) < per_group:
            counts[group] = counts.get(group, 0) + 1
            chosen.append(sid)
    return chosen


def index_session_dirs(raw_root: str | Path) -> dict[str, Path]:
    """Map ``MRI ID`` to its folder, wherever the archives were extracted."""
    found: dict[str, Path] = {}
    for p in sorted(Path(raw_root).rglob("OAS2_*_MR*")):
        if p.is_dir():
            found.setdefault(p.name, p)
    return found


def find_scan(session_dir: Path, run: int = 1) -> Path:
    """Locate the ``mpr-<run>`` acquisition inside ``<session>/RAW``."""
    raw = session_dir / "RAW"
    for suffix in SCAN_SUFFIXES:
        candidates = sorted(raw.glob(f"mpr-{run}*{suffix}"))
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"No mpr-{run} scan in {raw}")


def _to_nifti(src: Path, dst: Path) -> None:
    img = nib.load(str(src))
    if not isinstance(img, nib.spatialimages.SpatialImage):
        raise ValueError(f"Not a spatial image: {src}")
    data = np.asarray(img.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    out = nib.Nifti1Image(data, img.affine)
    out.header.set_xyzt_units("mm")
    dst.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(dst))


def _import_ants() -> object:
    try:
        import ants
    except ImportError as exc:
        raise RuntimeError(
            'Registration needs ANTsPy: pip install -e ".[register]" '
            "(or pass --no-register to only test the file layout)"
        ) from exc
    return ants


def _resave(src: Path, dst: Path, ants: object) -> None:
    """Write the baseline through ANTs too, so its header matches the registered scans."""
    ants.image_write(ants.image_read(str(src)), str(dst))  # type: ignore[attr-defined]


def _register_to(fixed: Path, moving: Path, dst: Path, ants: object) -> None:
    """Rigidly register ``moving`` onto ``fixed``'s voxel grid with ANTsPy."""
    fixed_img = ants.image_read(str(fixed))  # type: ignore[attr-defined]
    moving_img = ants.image_read(str(moving))  # type: ignore[attr-defined]
    reg = ants.registration(  # type: ignore[attr-defined]
        fixed=fixed_img, moving=moving_img, type_of_transform="Rigid"
    )
    ants.image_write(reg["warpedmovout"], str(dst))  # type: ignore[attr-defined]


def _write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def convert_oasis2(
    raw_root: str | Path,
    demographics: str | Path,
    output: str | Path,
    subjects: Sequence[str] | None = None,
    per_group: int | None = None,
    run: int = 1,
    register: bool = True,
    overwrite: bool = False,
    ants_module: object = None,
) -> Path:
    """Write a BIDS dataset for the selected OASIS-2 subjects and return its root."""
    output = Path(output)
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists (use overwrite=True)")
        shutil.rmtree(output)

    sessions = read_demographics(demographics)
    chosen = select_subjects(sessions, subjects, per_group)
    if not chosen:
        raise ValueError("No subjects selected")
    dirs = index_session_dirs(raw_root)
    ants = (ants_module or _import_ants()) if register else None

    participants: list[dict[str, object]] = []
    for sid in chosen:
        subj = sorted((s for s in sessions if s.subject_id == sid), key=lambda s: s.days)
        present = [s for s in subj if s.mri_id in dirs]
        if len(present) < len(subj):
            missing = [s.mri_id for s in subj if s.mri_id not in dirs]
            logger.warning("%s: session folders not found under %s: %s", sid, raw_root, missing)
        if len(present) < 2:
            logger.warning("%s: skipped, fewer than 2 sessions on disk", sid)
            continue

        base = present[0]
        rows: list[dict[str, object]] = []
        baseline_path: Path | None = None
        for s in present:
            dst = (
                output
                / s.bids_subject
                / s.bids_session
                / "anat"
                / f"{s.bids_subject}_{s.bids_session}_T1w.nii.gz"
            )
            src = find_scan(dirs[s.mri_id], run)
            if ants is None:
                _to_nifti(src, dst)
            else:
                tmp = dst.with_name(dst.name.replace("_T1w", "_unregistered"))
                _to_nifti(src, tmp)
                if baseline_path is None:
                    _resave(tmp, dst, ants)
                else:
                    _register_to(baseline_path, tmp, dst, ants)
                tmp.unlink()
            baseline_path = baseline_path or dst
            rows.append(
                {
                    "session_id": s.bids_session,
                    "days_since_baseline": round(s.days - base.days),
                    "diagnosis": cdr_to_diagnosis(s.cdr) or "n/a",
                    "cdr": "n/a" if s.cdr is None else s.cdr,
                    "source_mri_id": s.mri_id,
                }
            )
        _write_tsv(output / base.bids_subject / f"{base.bids_subject}_sessions.tsv", rows)
        participants.append(
            {
                "participant_id": base.bids_subject,
                "diagnosis": cdr_to_diagnosis(base.cdr) or "n/a",
                "oasis_group": base.group,
                "age": base.age or "n/a",
                "sex": base.sex or "n/a",
            }
        )

    if not participants:
        raise ValueError("No selected subject had 2 or more sessions on disk")
    _write_tsv(output / "participants.tsv", participants)
    (output / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "OASIS-2 subset converted by admri",
                "BIDSVersion": "1.9.0",
                "DatasetType": "raw",
                "GeneratedBy": [
                    {
                        "Name": "admri.adapters.oasis2",
                        "Description": f"mpr-{run}; rigid registration to baseline: {register}",
                    }
                ],
                "License": "OASIS Data Use Agreement; do not redistribute",
            },
            indent=2,
        )
        + "\n"
    )
    if not register:
        logger.warning(
            "Scans were NOT registered: delta images from this dataset are not meaningful"
        )
    return output
