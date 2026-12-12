"""OASIS-2 adapter, tested on a small fake archive with the OASIS-2 layout."""

from __future__ import annotations

import csv
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from admri.adapters.oasis2 import (
    cdr_to_diagnosis,
    convert_oasis2,
    find_scan,
    read_demographics,
    select_subjects,
)
from admri.audit import audit
from admri.bids import discover_bids
from admri.cli import main
from admri.pipeline import run_pipeline
from admri.synthetic import render_phantom

SHAPE = (40, 44, 40)
COLUMNS = ["Subject ID", "MRI ID", "Group", "Visit", "MR Delay", "M/F", "Age", "CDR"]
# subject, group, [(visit, delay, cdr)]
COHORT = [
    ("OAS2_0001", "Nondemented", [(1, 0, 0.0), (2, 457, 0.0)]),
    ("OAS2_0002", "Demented", [(1, 0, 0.5), (2, 560, 1.0), (3, 1895, 1.0)]),
    ("OAS2_0004", "Nondemented", [(1, 0, 0.0), (2, 538, 0.0)]),
    ("OAS2_0005", "Converted", [(1, 0, 0.0), (2, 1010, 0.5)]),
    ("OAS2_0007", "Demented", [(1, 0, 0.5), (3, 518, 0.5)]),
    ("OAS2_0008", "Nondemented", [(1, 0, 0.0)]),  # single visit: not eligible
    ("OAS2_0009", "Demented", [(1, 0, 0.5), (2, 576, 0.5)]),
    ("OAS2_0010", "Nondemented", [(1, 0, 0.0), (2, 600, 0.0)]),
]


class FakeAnts:
    """Stands in for ANTsPy: 'registration' returns the moving image on the fixed grid."""

    def __init__(self) -> None:
        self.calls = 0

    def image_read(self, path: str) -> nib.Nifti1Image:
        return nib.load(path)

    def registration(self, fixed, moving, type_of_transform):
        assert type_of_transform == "Rigid"
        self.calls += 1
        data = np.asarray(moving.dataobj, dtype=np.float32)
        return {"warpedmovout": nib.Nifti1Image(data, fixed.affine)}

    def image_write(self, img: nib.Nifti1Image, path: str) -> None:
        nib.save(img, path)


@pytest.fixture(scope="module")
def oasis(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("oasis2")
    rng = np.random.default_rng(3)
    rows = []
    for i, (sid, group, visits) in enumerate(COHORT):
        # Spread subjects across both archive parts, as in the real download.
        part = root / ("OAS2_RAW_PART1" if i < 4 else "OAS2_RAW_PART2")
        for visit, delay, cdr in visits:
            mri = f"{sid}_MR{visit}"
            rows.append([sid, mri, group, visit, delay, "F", 70 + visit, cdr])
            raw = part / mri / "RAW"
            raw.mkdir(parents=True)
            for run in (1, 2):
                img = render_phantom(SHAPE, 1.0, 1.0 - 0.01 * visit, 1.0 + 0.05 * visit, rng)
                pair = nib.Nifti1Pair(np.round(img).astype(np.int16), np.diag([3, 3, 3, 1.0]))
                nib.save(pair, str(raw / f"mpr-{run}.nifti.img"))
    csv_path = root / "oasis_longitudinal.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([*COLUMNS, "MMSE"])
        w.writerows([[*r, ""] for r in rows])
    return SimpleNamespace(raw=root, csv=csv_path)


def test_cdr_mapping():
    assert [cdr_to_diagnosis(c) for c in (0, 0.5, 1, 2, None)] == ["CN", "MCI", "AD", "AD", None]


def test_reads_demographics(oasis):
    sessions = read_demographics(oasis.csv)
    assert len(sessions) == sum(len(v) for _, _, v in COHORT)
    s = sessions[0]
    assert (s.bids_subject, s.bids_session, s.cdr) == ("sub-OAS20001", "ses-01", 0.0)


def test_rejects_wrong_table(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_demographics(bad)
    empty = tmp_path / "empty.csv"
    empty.write_text("Subject ID,MRI ID\n")
    with pytest.raises(ValueError, match="No rows"):
        read_demographics(empty)


def test_subject_selection(oasis):
    sessions = read_demographics(oasis.csv)
    assert "OAS2_0008" not in select_subjects(sessions)
    assert select_subjects(sessions, per_group=1) == ["OAS2_0001", "OAS2_0002", "OAS2_0005"]
    assert select_subjects(sessions, subjects=["OAS2_0004", "OAS2_0001"]) == [
        "OAS2_0001",
        "OAS2_0004",
    ]
    with pytest.raises(ValueError, match="OAS2_0008"):
        select_subjects(sessions, subjects=["OAS2_0008"])


def test_find_scan(oasis, tmp_path):
    assert find_scan(oasis.raw / "OAS2_RAW_PART1" / "OAS2_0001_MR1", 2).name.startswith("mpr-2")
    with pytest.raises(FileNotFoundError):
        find_scan(tmp_path)


def test_convert_register_then_pipeline_and_audit(oasis, tmp_path):
    fake = FakeAnts()
    bids = convert_oasis2(oasis.raw, oasis.csv, tmp_path / "bids", ants_module=fake)
    subjects = {s.subject_id: s for s in discover_bids(bids)}
    assert len(subjects) == 7
    assert fake.calls == sum(len(v) - 1 for sid, _, v in COHORT if len(v) > 1)

    s = subjects["sub-OAS20002"]
    assert [x.session_id for x in s.sessions] == ["ses-01", "ses-02", "ses-03"]
    assert [x.days_since_baseline for x in s.sessions] == [0, 560, 1895]
    assert [x.diagnosis for x in s.sessions] == ["MCI", "AD", "AD"]
    assert s.attributes["oasis_group"] == "Demented"
    # Visit numbers are kept, so a missing visit leaves a gap rather than renumbering.
    assert [x.session_id for x in subjects["sub-OAS20007"].sessions] == ["ses-01", "ses-03"]
    assert not list(bids.rglob("*_unregistered*"))

    out = tmp_path / "out"
    result = run_pipeline(bids, out)
    assert result.version
    assert audit(out).ok

    with pytest.raises(FileExistsError):
        convert_oasis2(oasis.raw, oasis.csv, bids, ants_module=fake)


def test_skips_subjects_missing_on_disk(oasis, tmp_path, caplog):
    only_part1 = oasis.raw / "OAS2_RAW_PART1"
    bids = convert_oasis2(only_part1, oasis.csv, tmp_path / "bids", register=False)
    assert len(discover_bids(bids)) == 4
    assert "fewer than 2 sessions on disk" in caplog.text
    assert "NOT registered" in caplog.text
    with pytest.raises(ValueError, match="2 or more sessions on disk"):
        convert_oasis2(
            only_part1, oasis.csv, tmp_path / "b2", subjects=["OAS2_0009"], register=False
        )


def test_registration_needs_ants(oasis, tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_ants(name, *args, **kwargs):
        if name == "ants":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_ants)
    with pytest.raises(RuntimeError, match="ANTsPy"):
        convert_oasis2(oasis.raw, oasis.csv, tmp_path / "bids")


def test_cli(oasis, tmp_path, capsys):
    out = tmp_path / "bids"
    args = ["oasis2", str(oasis.raw), str(oasis.csv), str(out), "--per-group", "1"]
    assert main([*args, "--no-register"]) == 0
    assert "written as BIDS" in capsys.readouterr().out
    assert len(discover_bids(out)) == 3
    assert main([*args, "--no-register", "--overwrite", "--run", "2"]) == 0
