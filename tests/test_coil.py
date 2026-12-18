from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from cunibs._files import plain
from cunibs.coil import Coil, bundled_coils

BUNDLED = sorted(bundled_coils().items())

_CCD = """\
# brand=Test;coilname=Synth;dIdtmax=100.0
2
# x y z mx my mz
0.0 0.0 0.0 0.0 0.0 1.0
0.01 0.0 0.0 0.0 0.0 -1.0
"""


def test_a_ccd_coil_saves_to_a_file_that_loads_back(tmp_path):
    ccd = tmp_path / "synth.ccd"
    ccd.write_text(_CCD)
    h5 = tmp_path / "synth.h5"
    Coil.load(ccd).save(h5)

    c = Coil.load(h5)
    assert c.name == "Synth"
    assert c.metadata == Coil.load(ccd).metadata and c.metadata["brand"] == "Test"
    assert c.casing_m is None
    # The header is A/us; the field is A/s. The raw string survives in metadata.
    assert c.didt_max == 100.0e6
    assert c.metadata is not None and c.metadata["dIdtmax"] == "100.0"
    np.testing.assert_allclose(c.positions_m, [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]])
    np.testing.assert_allclose(c.moments, [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    assert c.positions_m.shape == (2, 3) and c.moments.shape == (2, 3)


def test_bundled_didt_max_is_in_a_per_s():
    """dIdtmax is stored in A/us and exposed in A/s, so didt=coil.didt_max is a real pulse."""
    c = Coil.load("MagStim_D70")
    assert c.metadata is not None and c.metadata["dIdtmax"] == "114.73"
    assert c.didt_max == pytest.approx(114.73e6)


def test_registry_is_not_empty():
    assert len(BUNDLED) >= 25


def test_bundled_coils_is_reachable_from_the_top_level():
    """Enumerating the models is the discovery path, so it has to be visible on `cunibs`."""
    import cunibs

    assert cunibs.bundled_coils() == bundled_coils()
    assert "bundled_coils" in cunibs.__all__


def test_repr_names_the_coil_rather_than_dumping_its_dipoles():
    """A dataclass repr prints both tables in full, which is what enumerating the set would show."""
    c = Coil.load("MagStim_D70")
    text = repr(c)
    assert text == f"Coil(name={c.name!r}, n_dipoles={c.n_dipoles}, didt_max={c.didt_max!r})"
    assert c.n_dipoles == c.positions_m.shape[0]
    assert "array" not in text


@pytest.mark.parametrize("path", [p for _, p in BUNDLED], ids=[n for n, _ in BUNDLED])
def test_all_bundled_coils_load(path):
    c = Coil.load(path)
    n = c.positions_m.shape[0]
    assert n > 0
    assert c.positions_m.shape == (n, 3) and c.moments.shape == (n, 3)
    assert c.positions_m.dtype == np.float64 and c.moments.dtype == np.float64
    assert np.isfinite(c.positions_m).all() and np.isfinite(c.moments).all()
    # Dipoles live within a metre of the coil origin; a unit slip would be visible here.
    assert np.abs(c.positions_m).max() < 1.0
    assert np.abs(c.moments).max() > 0.0
    assert c.name
    # A/s, not the A/us the header carries: every bundled coil rates >= 84 A/us.
    assert c.didt_max is None or c.didt_max > 1e7
    assert c.metadata is not None and "coilname" in c.metadata


def test_coil_is_frozen():
    c = Coil.load("MagStim_D70")
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.name = "other"  # ty:ignore[invalid-assignment]


def test_load_keeps_every_dipole_of_a_ccd_without_a_comment_line(tmp_path):
    ccd = tmp_path / "synth.ccd"
    ccd.write_text("".join(line for line in _CCD.splitlines(True) if "x y z" not in line))
    assert Coil.load(ccd).n_dipoles == 2


def test_load_reads_a_ccd_with_a_comment_where_the_count_would_be(tmp_path):
    """Older SimNIBS files state the count only in the header's prose."""
    ccd = tmp_path / "legacy.ccd"
    ccd.write_text("".join(line for line in _CCD.splitlines(True) if line.strip() != "2"))
    assert Coil.load(ccd).n_dipoles == 2


def test_load_reads_a_ccd_that_rates_no_didt(tmp_path):
    ccd = tmp_path / "unrated.ccd"
    ccd.write_text(_CCD.replace("dIdtmax=100.0", "dIdtmax=none"))
    assert Coil.load(ccd).didt_max is None


def test_load_rejects_more_dipoles_than_the_ccd_declares(tmp_path):
    ccd = tmp_path / "long.ccd"
    ccd.write_text(_CCD + "0.02 0.0 0.0 0.0 0.0 1.0\n")
    with pytest.raises(ValueError, match="header says 2 dipoles, found 3"):
        Coil.load(ccd)


def test_load_rejects_a_dipole_count_the_ccd_does_not_hold(tmp_path):
    ccd = tmp_path / "synth.ccd"
    ccd.write_text(_CCD.replace("\n2\n", "\n3\n", 1))
    with pytest.raises(ValueError, match="header says 3 dipoles, found 2"):
        Coil.load(ccd)


@pytest.mark.parametrize("name", ["MagStim_D70", "MagVenture_C-B70"])
def test_a_bundled_coil_round_trips_through_save(tmp_path, name):
    coil = Coil.load(name)
    coil.save(tmp_path / "coil.h5")
    loaded = Coil.load(tmp_path / "coil.h5")
    assert (loaded.name, loaded.didt_max, loaded.metadata) == (
        coil.name,
        coil.didt_max,
        coil.metadata,
    )
    for attr in ("positions_m", "moments", "casing_m", "_equivalent"):
        np.testing.assert_array_equal(getattr(loaded, attr), getattr(coil, attr), err_msg=attr)


def test_a_coil_of_dipoles_alone_round_trips_through_save(tmp_path):
    coil = Coil(np.zeros((3, 3)), np.ones((3, 3)), name="bare")
    coil.save(tmp_path / "bare.h5")
    loaded = Coil.load(tmp_path / "bare.h5")
    assert loaded.name == "bare" and loaded.didt_max is None and loaded.metadata == {}
    assert loaded.casing_m is None and loaded._equivalent is None
    np.testing.assert_array_equal(loaded.moments, coil.moments)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (b"bytes", "bytes"),
        ("plain", "plain"),
        (np.float64(1.5), 1.5),
        (np.int64(7), 7),
        (np.array([1, 2]), "[1 2]"),
    ],
)
def test_plain_handles_bytes_and_np_scalars(raw, expected):
    assert plain(raw) == expected


def test_load_takes_a_bundled_name():
    by_name = Coil.load("MagStim_D70")
    by_path = Coil.load(bundled_coils()["MagStim_D70"])
    np.testing.assert_array_equal(by_name.positions_m, by_path.positions_m)
    assert by_name.name == by_path.name


def test_load_names_the_bundled_models_when_nothing_matches():
    with pytest.raises(FileNotFoundError, match="MagStim_D70"):
        Coil.load("MagStim_D71")


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_coil_rejects_non_finite_dipoles(bad):
    positions, moments = np.zeros((2, 3)), np.ones((2, 3))
    positions[1, 0] = bad
    with pytest.raises(ValueError, match="must be finite"):
        Coil(positions, moments)
    with pytest.raises(ValueError, match="must be finite"):
        Coil(moments, positions)


@pytest.mark.parametrize(
    ("positions", "moments"),
    [
        (np.zeros((2, 3)), np.ones((3, 3))),
        (np.zeros((2, 2)), np.ones((2, 2))),
        (np.zeros(3), np.ones(3)),
    ],
)
def test_coil_rejects_dipoles_that_are_not_paired_three_vectors(positions, moments):
    with pytest.raises(ValueError, match=r"must both be \(n, 3\)"):
        Coil(positions, moments)


def test_coil_rejects_a_coil_with_no_dipoles(tmp_path):
    with pytest.raises(ValueError, match="at least one dipole"):
        Coil(np.empty((0, 3)), np.empty((0, 3)))
    ccd = tmp_path / "empty.ccd"
    ccd.write_text("# dIdtmax=100.0\n0\n")
    with pytest.raises(ValueError, match="at least one dipole"):
        Coil.load(ccd)


def test_coil_keeps_its_own_read_only_arrays():
    """The device arrays cached per coil would not follow an edit of the host ones."""
    positions, moments = np.zeros((2, 3)), np.ones((2, 3))
    casing = np.zeros((1, 3, 3))
    coil = Coil(positions, moments, casing_m=casing)
    positions += 1.0
    casing += 1.0
    assert not coil.positions_m.any() and not coil.casing_m.any()
    for array in (coil.positions_m, coil.moments, coil.casing_m):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 5.0


def test_coil_takes_any_array_like_as_float64():
    c = Coil([[0, 0, 0]], np.ones((1, 3), np.float32))
    assert c.positions_m.dtype == c.moments.dtype == np.float64
    assert c.n_dipoles == 1


def test_load_rejects_a_file_of_another_kind(tmp_path, cube_mesh):
    cube_mesh.save(tmp_path / "mesh.h5")
    with pytest.raises(ValueError, match="not a cuNIBS coil file"):
        Coil.load(tmp_path / "mesh.h5")


def test_load_finds_a_bundled_name_despite_a_directory_called_that(tmp_path, monkeypatch):
    (tmp_path / "MagStim_D70").mkdir()
    monkeypatch.chdir(tmp_path)
    assert Coil.load("MagStim_D70").n_dipoles > 0


def test_coils_compare_by_identity_and_hash():
    a, b = Coil.load("MagStim_D70"), Coil.load("MagStim_D70")
    assert a != b
    assert len({a, b, a}) == 2


def test_load_rejects_ccd_rows_that_are_not_six_columns(tmp_path):
    ccd = tmp_path / "short.ccd"
    ccd.write_text("# name=Bad\n1\n0.0 0.0 0.0 1.0 0.0\n")
    with pytest.raises(ValueError, match="6 columns"):
        Coil.load(ccd)
