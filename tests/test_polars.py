"""The Polars features must equal the pandas/NumPy features on every row.

Runs on the same synthetic files as the other tests: a LOBSTER-format day
and Tardis-format Binance days with a planted queue-imbalance effect.
"""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

from lobofi import crypto as C  # noqa: E402
from lobofi import polars_features as P  # noqa: E402
from lobofi import studies as S  # noqa: E402
from lobofi.io import OPEN, TICK  # noqa: E402
from test_crypto import synthetic_day  # noqa: E402
from test_features import synthetic  # noqa: E402

COLS = S.FEATURES + ["spread", "mid", "depth_norm", "activity", "qi_x_activity"] + \
    [f"y_{h}s" for h in S.HORIZONS] + [f"spread_exit_{h}s" for h in S.HORIZONS]


def assert_frames_match(ref, new):
    for c in COLS:
        a, b = np.asarray(ref[c], float), np.asarray(new[c], float)
        assert a.shape == b.shape, c
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{c}: missing values differ"
        np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=c)


@pytest.fixture(scope="module")
def lobster_file(tmp_path_factory):
    df = synthetic(n=20_000, seed=4)
    df["time"] = np.sort(np.random.default_rng(5).uniform(OPEN + 0.001, OPEN + 23_399, len(df)))
    df.loc[0, "time"] = OPEN + 0.001                     # the book exists from the open
    rng = np.random.default_rng(6)
    df.loc[rng.random(len(df)) < 0.2, "type"] = 4       # some executions, so trade imbalance is defined
    df.loc[10:12, "time"] = df.loc[10, "time"]          # shared timestamps
    df.loc[500, "time"] = float(int(df.loc[500, "time"]))  # an event exactly on a second
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    p = tmp_path_factory.mktemp("lob") / "LOBSTER_SYN_compact.csv.gz"
    df.to_csv(p, index=False, float_format="%.9f")
    return p


def test_lobster_bars_and_features_match(lobster_file):
    ref_df = pd.read_csv(lobster_file, float_precision="round_trip")
    ref = S.grid_frame(ref_df)
    grid = P.lobster_grid(lobster_file)
    new = P.to_numpy_frame(P.features(grid, TICK), ref["t"])
    assert len(new["mid"]) == len(ref["mid"])
    assert_frames_match(ref, new)


def test_lobster_replication_matches(lobster_file):
    ref_df = pd.read_csv(lobster_file, float_precision="round_trip")
    ref = [r["r2_ofi"] for r in S.replicate_cks(ref_df)]
    new = P.cks_r2(P.lobster_grid(lobster_file), TICK)["r2"].to_list()
    assert len(ref) == len(new) == 13
    np.testing.assert_allclose(new, ref, rtol=1e-9)


@pytest.fixture(scope="module")
def tardis_days(tmp_path_factory):
    d = tmp_path_factory.mktemp("tardis")
    days = [dt.date(2026, m, 1) for m in range(1, 5)]
    paths = []
    for i, day in enumerate(days):
        p = d / f"BTCUSDT_{day}.csv.gz"
        synthetic_day(p, day, n=30_000, seed=10 + i)
        paths.append(p)
    return days, paths


def test_tardis_bars_and_features_match(tardis_days):
    days, paths = tardis_days
    for day, p in zip(days, paths):
        s, g, _ = C.process_day(p, day, 0.1, chunksize=7_777)
        ref = C.day_frame(s, g)
        grid, _ = P.tardis_grid(p, day, 0.1)
        for k in ("bid", "ask", "bidsize", "asksize", "cumofi"):
            np.testing.assert_allclose(grid[k].fill_null(np.nan).to_numpy(), s[k],
                                       rtol=1e-12, atol=1e-9, equal_nan=True, err_msg=k)
        assert_frames_match(ref, P.to_numpy_frame(P.features(grid, 1.0), g))
        ref_cks = C.cks_day(s, g)
        new_cks = P.cks_r2(grid, 1.0, min_n=30)["r2"].mean()
        assert abs(ref_cks - new_cks) < 1e-12


def test_fractional_sizes_are_not_truncated():
    from lobofi import features as F
    e = F.event_ofi(np.array([10, 10]), np.array([1.0, 3.9]), np.array([11, 11]), np.array([2.0, 2.0]))
    assert e.dtype == np.float64 and e[1] == pytest.approx(2.9)
    ints = F.event_ofi(np.array([10, 10]), np.array([1, 4]), np.array([11, 11]), np.array([2, 2]))
    assert ints.dtype == np.int64 and ints[1] == 3


def test_legacy_column_reproduces_the_old_truncation(tardis_days):
    days, paths = tardis_days
    ev = P.tardis_events(paths[0], 0.1).collect()
    e = ev["e"].to_numpy()
    legacy = np.diff(np.r_[0, ev[P.LEGACY].to_numpy()])
    assert np.array_equal(legacy, np.trunc(e).astype(np.int64))


def test_parquet_round_trip_gives_same_events(tardis_days, tmp_path):
    days, paths = tardis_days
    pq = P.write_parquet_once(paths[0], tmp_path / "d.parquet")
    a = P.tardis_events(paths[0], 0.1).collect()
    b = P.tardis_events(pq, 0.1).collect()
    assert a.equals(b)


def test_off_grid_prices_are_refused(tmp_path):
    p = tmp_path / "bad.csv.gz"
    raw = synthetic_day(p, dt.date(2026, 1, 1), n=2_000, seed=1)
    raw.loc[7, "bid_price"] = raw.loc[7, "bid_price"] + 0.05
    raw.to_csv(p, index=False, compression="gzip")
    with pytest.raises(ValueError):
        P.tardis_grid(p, dt.date(2026, 1, 1), 0.1)
