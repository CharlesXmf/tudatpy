"""Offline tests for TDB-to-UTC conversion of Horizons ephemerides query epochs.

These tests mock astroquery and do not require a network connection.
"""

import datetime
import warnings

import numpy as np
import pytest
from astropy.table import Table
from astropy.time import Time
from erfa import ErfaWarning

from tudatpy import constants
from tudatpy.astro import time_representation
from tudatpy.astro.time_representation import DateTime
from tudatpy.data_input.environment_data.horizons import HorizonsQuery

# TDB-UTC after 2017 is 32.184 s (TT-TAI) + 37 s (TAI-UTC) plus a ~1.6 ms TDB-TT term.
_TDB_MINUS_UTC_SINCE_2017_S = 69.184
_TDB_TT_TOLERANCE_S = 0.002
_JULIAN_DAY_ON_J2000 = 2451545.0
_SECONDS_PER_DAY = 86400.0


def _tdb_seconds_since_j2000(iso_tdb: str) -> float:
    """Convert a TDB calendar string to seconds since J2000 TDB, as HorizonsQuery does."""
    return (Time(iso_tdb, scale="tdb").jd - _JULIAN_DAY_ON_J2000) * _SECONDS_PER_DAY


def _jd_offset_seconds(tdb_jd, utc_jd):
    return (np.asarray(tdb_jd, dtype=float) - np.asarray(utc_jd, dtype=float)) * _SECONDS_PER_DAY


class _EpochCapture(Exception):
    """Raised by a mocked astroquery call after recording the epochs it received."""


def test_list_epochs_converted_from_tdb_jd_to_utc_jd():
    """A TDB Julian day list is shifted by TDB-UTC before being sent to Horizons."""
    tdb_jd = Time("2022-01-01 00:00:00", scale="tdb", precision=9).jd
    utc_jd = HorizonsQuery._convert_horizons_epochs_tdb_to_utc(np.array([tdb_jd]))

    assert _jd_offset_seconds(tdb_jd, utc_jd)[0] == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )


def test_python_list_of_julian_days_is_converted_to_a_list():
    tdb_jd = float(Time("2022-01-01 00:00:00", scale="tdb", precision=9).jd)
    utc_jd = HorizonsQuery._convert_horizons_epochs_tdb_to_utc([tdb_jd, tdb_jd + 1.0])

    assert isinstance(utc_jd, list)
    assert len(utc_jd) == 2
    assert _jd_offset_seconds(tdb_jd, utc_jd[0]) == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )


def test_valid_date_conversion_does_not_warn():
    tdb_jd = Time("2022-01-01 00:00:00", scale="tdb", precision=9).jd
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", ErfaWarning)
        HorizonsQuery._convert_horizons_epochs_tdb_to_utc(np.array([tdb_jd]))


def test_range_epochs_converted_from_tdb_calendar_strings():
    tdb_start = "2022-01-01 00:00:00.000000"
    tdb_stop = "2022-01-02 00:00:00.000000"
    converted = HorizonsQuery._convert_horizons_epochs_tdb_to_utc(
        {"start": tdb_start, "stop": tdb_stop, "step": "1d"}
    )

    assert converted["step"] == "1d"
    start_utc = Time(converted["start"], format="iso", scale="utc")
    stop_utc = Time(converted["stop"], format="iso", scale="utc")
    start_tdb = Time(tdb_start, format="iso", scale="tdb")
    stop_tdb = Time(tdb_stop, format="iso", scale="tdb")
    assert (start_tdb.jd - start_utc.jd) * _SECONDS_PER_DAY == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )
    assert (stop_tdb.jd - stop_utc.jd) * _SECONDS_PER_DAY == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )


def test_future_epoch_uses_last_known_leap_second_instead_of_raising():
    """Dates after Tudat's leap-second table still convert via astropy/ERFA."""
    tdb_jd = Time("2029-04-13 21:46:00", scale="tdb", precision=9).jd
    utc_jd = HorizonsQuery._convert_horizons_epochs_tdb_to_utc(np.array([tdb_jd]))

    assert _jd_offset_seconds(tdb_jd, utc_jd)[0] == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )


def test_future_epoch_warns_that_tai_utc_is_held_constant():
    tdb_jd = Time("2100-01-01 00:00:00", scale="tdb", precision=9).jd
    with pytest.warns(UserWarning, match="last published leap second"):
        HorizonsQuery._convert_horizons_epochs_tdb_to_utc(np.array([tdb_jd]))


def test_conversion_matches_tudat_for_dates_inside_leap_second_table():
    """Astropy conversion must agree with Tudat where Tudat can convert."""
    epoch_tdb = DateTime(2022, 1, 1).to_epoch()
    converter = time_representation.default_time_scale_converter()
    epoch_utc = converter.convert_time(
        input_scale=time_representation.tdb_scale,
        output_scale=time_representation.utc_scale,
        input_value=epoch_tdb,
    )
    jd_tdb = epoch_tdb / constants.JULIAN_DAY + constants.JULIAN_DAY_ON_J2000
    jd_utc = HorizonsQuery._convert_horizons_epochs_tdb_to_utc(np.array([jd_tdb]))[0]
    converted_seconds = (jd_utc - constants.JULIAN_DAY_ON_J2000) * constants.JULIAN_DAY

    assert converted_seconds == pytest.approx(epoch_utc, abs=1e-3)


def test_ephemerides_passes_utc_epochs_to_astroquery(monkeypatch):
    """HorizonsQuery.ephemerides must convert TDB query epochs to UTC."""
    epoch_tdb_seconds = _tdb_seconds_since_j2000("2022-01-01 00:00:00")
    query = HorizonsQuery(
        query_id="399",
        location="@10",
        epoch_list=[epoch_tdb_seconds],
    )
    original_epochs = np.array(query.queries[0].epochs, dtype=float, copy=True)
    captured = {}

    def fake_ephemerides(*args, **kwargs):
        captured["epochs"] = np.array(query.queries[0].epochs, dtype=float, copy=True)
        raise _EpochCapture()

    monkeypatch.setattr(query.queries[0], "ephemerides", fake_ephemerides)

    with pytest.raises(_EpochCapture):
        query.ephemerides()

    expected_utc = HorizonsQuery._convert_horizons_epochs_tdb_to_utc(original_epochs)
    np.testing.assert_allclose(captured["epochs"], expected_utc, atol=1e-12)
    assert _jd_offset_seconds(original_epochs, captured["epochs"])[0] == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )
    # Vector queries must still see the original TDB epochs.
    np.testing.assert_array_equal(query.queries[0].epochs, original_epochs)


def test_ephemerides_converts_range_epochs_and_restores_tdb(monkeypatch):
    query = HorizonsQuery(
        query_id="399",
        location="@10",
        epoch_start=datetime.datetime(2022, 1, 1),
        epoch_end=datetime.datetime(2022, 1, 2),
        epoch_step="1d",
    )
    original_epochs = dict(query.queries[0].epochs)
    captured = {}

    def fake_ephemerides(*args, **kwargs):
        captured["epochs"] = dict(query.queries[0].epochs)
        raise _EpochCapture()

    monkeypatch.setattr(query.queries[0], "ephemerides", fake_ephemerides)

    with pytest.raises(_EpochCapture):
        query.ephemerides()

    assert captured["epochs"]["step"] == "1d"
    assert captured["epochs"]["start"] != original_epochs["start"]
    expected = HorizonsQuery._convert_horizons_epochs_tdb_to_utc(original_epochs)
    assert captured["epochs"]["start"] == expected["start"]
    assert captured["epochs"]["stop"] == expected["stop"]
    assert query.queries[0].epochs == original_epochs


def test_ephemerides_restores_tdb_epochs_if_conversion_fails(monkeypatch):
    epoch_tdb_seconds = _tdb_seconds_since_j2000("2022-01-01 00:00:00")
    query = HorizonsQuery(
        query_id="399",
        location="@10",
        epoch_list=[epoch_tdb_seconds],
    )
    original_epochs = np.array(query.queries[0].epochs, dtype=float, copy=True)

    def fail_conversion(epochs):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(query, "_convert_horizons_epochs_tdb_to_utc", fail_conversion)

    with pytest.raises(RuntimeError, match="conversion failed"):
        query.ephemerides()

    np.testing.assert_array_equal(query.queries[0].epochs, original_epochs)


def test_add_time_columns_interprets_horizons_tags_as_utc():
    """Returned Horizons ephemerides tags are UTC and must be labelled as such."""
    query = HorizonsQuery(query_id="399", location="@10", epoch_list=[0.0])
    table = Table({"datetime_str": np.array(["2022-Jan-01 00:00:00.000"])})

    result = query._add_time_columns(table, input_scale="UTC")
    utc_seconds = result["epoch_seconds_UTC"][0]
    tdb_seconds = result["epoch_seconds_TDB"][0]

    expected_utc = DateTime.from_python_datetime(datetime.datetime(2022, 1, 1)).to_epoch()
    assert utc_seconds == pytest.approx(expected_utc, abs=1e-6)
    assert tdb_seconds - utc_seconds == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )


def test_add_time_columns_falls_back_to_astropy_when_tudat_rejects(monkeypatch):
    query = HorizonsQuery(query_id="399", location="@10", epoch_list=[0.0])
    table = Table({"datetime_str": np.array(["2022-Jan-01 00:00:00.000"])})

    class _RaisingConverter:
        def convert_time(self, *args, **kwargs):
            raise RuntimeError("Provided calendar date cannot properly give Delta AT")

    monkeypatch.setattr(
        time_representation, "default_time_scale_converter", lambda: _RaisingConverter()
    )

    result = query._add_time_columns(table, input_scale="UTC")
    utc_seconds = result["epoch_seconds_UTC"][0]
    tdb_seconds = result["epoch_seconds_TDB"][0]
    assert tdb_seconds - utc_seconds == pytest.approx(
        _TDB_MINUS_UTC_SINCE_2017_S, abs=_TDB_TT_TOLERANCE_S
    )
