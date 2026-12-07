"""The same features as features.py / studies.py, built with Polars.

Used by notebooks/order_flow_polars_plotly.ipynb and checked row by row
against the pandas/NumPy pipeline in tests/test_polars.py.

Definitions are unchanged:
    event OFI   e_n = 1{Pb_n >= Pb_n-1} qb_n - 1{Pb_n <= Pb_n-1} qb_n-1
                    - 1{Pa_n <= Pa_n-1} qa_n + 1{Pa_n >= Pa_n-1} qa_n-1      (e_0 = 0)
    queue imbalance  (qb - qa) / (qb + qa)
No-lookahead rule, also unchanged: the state on grid second t is the last
event with time <= t. That is a one-second bar closed on the right and
labelled by its right edge, (t-1, t], which is what group_by_dynamic(...,
closed="right", label="right") builds. Seconds with no events take the last
earlier bar, via join_asof(strategy="backward").
"""
import datetime as dt
from pathlib import Path

import polars as pl

from .io import CLOSE, OPEN, TICK

DEPTH_LOOKBACK = 300
OFI_WINDOWS = (1, 5, 30)
HORIZONS = (1, 5, 30)
STATE = ["bid", "bidsize", "ask", "asksize", "cumofi"]
LEGACY = "cumofi_int"   # crypto OFI truncated to whole units, as the pipeline did before 15 Nov 2026
NS = 1_000_000_000


# --------------------------------------------------------------------------- events

def ofi_expr(over=None):
    """Event OFI on columns bid, bidsize, ask, asksize, previous row in file order."""
    def prev(c):
        e = pl.col(c).shift(1)
        return e.over(over) if over else e
    pb, qb, pa, qa = (pl.col(c) for c in ("bid", "bidsize", "ask", "asksize"))
    ppb, pqb, ppa, pqa = (prev(c) for c in ("bid", "bidsize", "ask", "asksize"))
    e = ((pb >= ppb).cast(pl.Int64) * qb
         - (pb <= ppb).cast(pl.Int64) * pqb
         - (pa <= ppa).cast(pl.Int64) * qa
         + (pa >= ppa).cast(pl.Int64) * pqa)
    return e.fill_null(0).alias("e")


def lobster_events(path) -> pl.LazyFrame:
    """LOBSTER compact file -> lazy events with a nanosecond timestamp and cumulative OFI."""
    lf = pl.scan_csv(path, schema_overrides={"time": pl.Float64})
    return (lf.select(
                (pl.col("time") * 1e9).round(0).cast(pl.Int64).cast(pl.Datetime("ns")).alias("ts"),
                pl.col("bid1").alias("bid"), pl.col("bidsize1").alias("bidsize"),
                pl.col("ask1").alias("ask"), pl.col("asksize1").alias("asksize"))
              .with_columns(ofi_expr())
              .with_columns(pl.col("e").cum_sum().alias("cumofi")))


def tardis_events(path, tick) -> pl.LazyFrame:
    """Tardis 'quotes' file (csv.gz or parquet) -> lazy events in integer ticks.

    Same cleaning as crypto.process_day: drop rows with an empty side or a
    crossed book, and hold the receipt time if it ever goes backwards.
    """
    path = str(path)
    lf = pl.scan_parquet(path) if path.endswith(".parquet") else pl.scan_csv(path)
    cols = ["local_timestamp", "ask_amount", "ask_price", "bid_price", "bid_amount"]
    q = (lf.select(cols)
           .drop_nulls(["ask_price", "bid_price", "ask_amount", "bid_amount"])
           .with_columns((pl.col("bid_price") / tick).alias("_qb"), (pl.col("ask_price") / tick).alias("_qa"))
           .with_columns(pl.col("_qb").round(0).cast(pl.Int64).alias("bid"),
                         pl.col("_qa").round(0).cast(pl.Int64).alias("ask"),
                         pl.max_horizontal((pl.col("_qb") - pl.col("_qb").round(0)).abs(),
                                           (pl.col("_qa") - pl.col("_qa").round(0)).abs()).alias("_offgrid"))
           .filter(pl.col("bid") < pl.col("ask"))
           .select(pl.col("local_timestamp").cum_max().cast(pl.Datetime("us")).alias("ts"),
                   "bid", pl.col("bid_amount").alias("bidsize"),
                   "ask", pl.col("ask_amount").alias("asksize"), "_offgrid")
           .with_columns(ofi_expr())
           .with_columns(pl.col("e").cum_sum().alias("cumofi"),
                         pl.col("e").cast(pl.Int64).cum_sum().alias(LEGACY)))
    return q


def check_on_grid(events: pl.DataFrame):
    worst = events["_offgrid"].max() if events.height else 0.0
    if worst is not None and worst > 1e-6:
        raise ValueError(f"prices off the tick grid by up to {worst:.2e} ticks")


# --------------------------------------------------------------------------- bars

def one_second_bars(events: pl.LazyFrame, grid_start: dt.datetime, n: int) -> pl.DataFrame:
    """Level-1 state and cumulative OFI on n one-second grid points from grid_start.

    group_by_dynamic makes one bar per second that had events, holding the
    last event in (t-1, t]. join_asof then gives every grid second the latest
    bar at or before it, so quiet seconds carry the previous state forward.
    """
    schema = events.collect_schema()
    unit = schema["ts"].time_unit
    state = STATE + ([LEGACY] if LEGACY in schema else [])
    bars = (events.select("ts", *state)
                  .set_sorted("ts")
                  .group_by_dynamic("ts", every="1s", closed="right", label="right")
                  .agg(pl.col(state).last()))
    grid = pl.LazyFrame({"ts": pl.datetime_range(grid_start, grid_start + dt.timedelta(seconds=n - 1),
                                                 "1s", time_unit=unit, eager=True)})
    return (grid.join_asof(bars, on="ts", strategy="backward")
                .with_columns(pl.col(state).cast(pl.Float64))
                .collect())


def lobster_grid(path) -> pl.DataFrame:
    """1-second grid from 09:30:01 to 16:00:00, as in studies.grid_frame."""
    start = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=OPEN + 1)
    return one_second_bars(lobster_events(path), start, int(CLOSE - OPEN))


def tardis_grid(path, day: dt.date, tick) -> tuple[pl.DataFrame, pl.DataFrame]:
    """1-second UTC grid for one day, 00:00:01 to 24:00:00, as in crypto.process_day."""
    ev = tardis_events(path, tick).collect()
    check_on_grid(ev)
    start = dt.datetime(day.year, day.month, day.day) + dt.timedelta(seconds=1)
    return one_second_bars(ev.lazy(), start, 86_400), ev


# --------------------------------------------------------------------------- features

def causal_mean(col: str, lag: int) -> pl.Expr:
    """Mean over the last `lag` grid points, skipping missing values; the first
    lag-1 points are missing, as in features.causal_mean."""
    x = pl.col(col)
    valid = x.is_not_null() & x.is_not_nan()
    s = pl.when(valid).then(x).otherwise(0.0).rolling_sum(lag, min_samples=lag)
    n = valid.cast(pl.Float64).rolling_sum(lag, min_samples=lag)
    return pl.when(n > 0).then(s / n).otherwise(None)


def features(grid: pl.DataFrame, tick: float, ofi_col: str = "cumofi") -> pl.DataFrame:
    """Same columns as studies.frame_from_sample, computed in Polars.
    ofi_col="cumofi_int" reproduces the legacy truncated crypto OFI."""
    g = grid.with_columns(pl.col(ofi_col).alias("_cum")).with_columns(
        ((pl.col("bidsize") + pl.col("asksize")) / 2).alias("_depth"),
        ((pl.col("bid") + pl.col("ask")) / 2 / tick).alias("mid"),
        ((pl.col("ask") - pl.col("bid")) / tick).alias("spread"),
        ((pl.col("bidsize") - pl.col("asksize")) / (pl.col("bidsize") + pl.col("asksize"))).alias("qi"),
    ).with_columns(
        causal_mean("_depth", DEPTH_LOOKBACK).alias("depth_norm"),
        (pl.col("mid") - pl.col("mid").shift(1)).abs().alias("_step"),
    ).with_columns(
        *[((pl.col("_cum") - pl.col("_cum").shift(k)) / pl.col("depth_norm")).alias(f"ofi_{k}s")
          for k in OFI_WINDOWS],
        causal_mean("_step", DEPTH_LOOKBACK).alias("activity"),
        *[(pl.col("mid").shift(-h) - pl.col("mid")).alias(f"y_{h}s") for h in HORIZONS],
        # written exactly as studies.py does it, so missing values line up too
        *[((pl.col("spread").shift(-h) - pl.col("spread")) + pl.col("spread")).alias(f"spread_exit_{h}s")
          for h in HORIZONS],
    ).with_columns((pl.col("qi") * pl.col("activity")).alias("qi_x_activity"))
    return g.drop("_depth", "_step", "_cum").fill_nan(None)


def to_numpy_frame(f: pl.DataFrame, t) -> dict:
    """Polars features as the dict of NumPy arrays the existing studies take."""
    out = {c: f[c].cast(pl.Float64).fill_null(float("nan")).to_numpy() for c in f.columns if c != "ts"}
    out["t"] = t
    return out


# --------------------------------------------------------------------------- replication

def cks_r2(grid: pl.DataFrame, tick: float, every: int = 10, window: int = 1800,
           first_label: float = 0.0, min_n: int = 0, ofi_col: str = "cumofi") -> pl.DataFrame:
    """Cont-Kukanov-Stoikov check: R^2 of the 10-second mid change on 10-second
    OFI, one regression per half hour. For a regression with an intercept,
    R^2 is the squared correlation, so Polars' corr does it in one expression."""
    g = grid.with_row_index("k").filter((pl.col("k") + 1) % every == 0)
    g = g.with_columns(
        ((pl.col("bid") + pl.col("ask")) / 2 / tick).diff().alias("dp"),
        pl.col(ofi_col).diff().alias("ofi"),
        (((pl.col("k") + 1).cast(pl.Float64) - first_label - 1e-9) // window).cast(pl.Int64).alias("w"),
    ).drop_nulls(["dp", "ofi"]).filter(pl.col("dp").is_not_nan() & pl.col("ofi").is_not_nan())
    return (g.group_by("w", maintain_order=True)
             .agg(pl.len().alias("n"), (pl.corr("dp", "ofi") ** 2).alias("r2"))
             .filter((pl.col("n") > min_n) & pl.col("r2").is_not_nan()))


def write_parquet_once(src: Path, dst: Path):
    """Convert a Tardis csv.gz to Parquet once; later scans read only the columns they need."""
    if not dst.exists():
        pl.scan_csv(src).sink_parquet(dst)
    return dst
