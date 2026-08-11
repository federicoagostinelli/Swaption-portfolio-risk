"""
Mathematical Engineering - Financial Engineering, FY 2025-2026
Risk Management - Exercise 1: Hedging a Swaption Portfolio
"""

from enum import Enum
import numpy as np
import pandas as pd
import datetime as dt
from utilities.date_functions import (
    year_frac_act_x,
    date_series,
    year_frac_30e_360,
)
from utilities.ex0_utilities import (
    get_discount_factor_by_zero_rates_linear_interp  
)
from scipy.stats import norm
from typing import Union, List, Tuple
from pathlib import Path


def load_market_data(path="mkt_data"):
    """
    Load and process the market data needed to bootstrap the discount curve.

    Parameters
    ----------
    path : str
        Folder containing:
        - dt.csv
        - depos.csv
        - futures.csv
        - expiry.csv
        - swaps.csv

    Returns
    -------
    today : pd.Timestamp
    settlement_date : pd.Timestamp
    df_depos : pd.DataFrame
    df_futures : pd.DataFrame
    df_swaps : pd.DataFrame
    """

    path = Path(path)

    # -------------------------
    # Reference dates
    # -------------------------
    df_dt = pd.read_csv(
        path / "dt.csv",
        index_col="Market",
        usecols=["Market", "TARGET"],
        converters={"TARGET": pd.to_datetime}
    )

    today = df_dt.loc["Today", "TARGET"] if "Today" in df_dt.index else df_dt.iloc[0]["TARGET"]
    settlement_date = (
        df_dt.loc["Settlement", "TARGET"]
        if "Settlement" in df_dt.index
        else df_dt.iloc[1]["TARGET"]
    )

    # -------------------------
    # Deposits
    # -------------------------
    depo_converter = lambda x: float(x) / 100.0  # noqa: E731

    df_depos = pd.read_csv(
        path / "depos.csv",
        index_col="Depos",
        usecols=["Depos", "ASK", "BID"],
        converters={
            "Depos": pd.to_datetime,
            "BID": depo_converter,
            "ASK": depo_converter
        }
    )

    # Optional mid quote
    df_depos["MID"] = 0.5 * (df_depos["BID"] + df_depos["ASK"])

    # -------------------------
    # Futures
    # Futures price -> rate: (100 - price)/100
    # -------------------------
    futures_converter = lambda x: (100.0 - float(x)) / 100.0  # noqa: E731

    futures = pd.read_csv(
        path / "futures.csv",
        index_col="Futures",
        usecols=["Futures", "ASK", "BID"],
        converters={
            "Futures": pd.to_datetime,
            "BID": futures_converter,
            "ASK": futures_converter
        }
    )

    expiry = pd.read_csv(
        path / "expiry.csv",
        index_col="Futures",
        usecols=["Futures", "Settle", "Expiry"],
        converters={
            "Futures": pd.to_datetime,
            "Settle": pd.to_datetime,
            "Expiry": pd.to_datetime
        }
    )

    df_futures = futures.join(expiry)
    df_futures["MID"] = 0.5 * (df_futures["BID"] + df_futures["ASK"])

    # -------------------------
    # Swaps
    # -------------------------
    swap_converter = lambda x: float(x) / 100.0  # noqa: E731

    df_swaps = pd.read_csv(
        path / "swaps.csv",
        index_col="Swaps",
        usecols=["Swaps", "BID", "ASK"],
        converters={
            "Swaps": pd.to_datetime,
            "BID": swap_converter,
            "ASK": swap_converter
        }
    )

    df_swaps["MID"] = 0.5 * (df_swaps["BID"] + df_swaps["ASK"])

    return today, settlement_date, df_depos, df_futures, df_swaps



class SwapType(Enum):
    """
    Types of swaptions.
    """

    RECEIVER = "receiver"
    PAYER = "payer"


def swaption_price_calculator(
    S0: float,
    strike: float,
    ref_date: Union[dt.date, pd.Timestamp],
    expiry: Union[dt.date, pd.Timestamp],
    underlying_expiry: Union[dt.date, pd.Timestamp],
    sigma_black: float,
    freq: int,
    discount_factors: pd.Series,
    swaption_type: SwapType = SwapType.RECEIVER,
    compute_delta: bool = False,
) -> Union[float, Tuple[float, float]]:
    """
    Return the swaption price defined by the input parameters.

    Parameters:
        S0 (float): Forward swap rate.
        strike (float): Swaption strike price.
        ref_date (Union[dt.date, pd.Timestamp]): Value date.
        expiry (Union[dt.date, pd.Timestamp]): Swaption expiry date.
        underlying_expiry (Union[dt.date, pd.Timestamp]): Underlying forward starting swap expiry.
        sigma_black (float): Swaption implied volatility.
        freq (int): Number of times a year the fixed leg pays the coupon.
        discount_factors (pd.Series): Discount factors.
        swaption_type (SwapType): Swaption type, default to receiver.

    Returns:
        Union[float, Tuple[float, float]]: Swaption price (and possibly delta).
    """

    ttm = year_frac_act_x(ref_date, expiry, 365)
    d1 = (np.log(S0 / strike) + 0.5 * (sigma_black**2) * ttm) / (sigma_black * np.sqrt(ttm)) 
    d2 = d1 - sigma_black * np.sqrt(ttm)

    fixed_leg_payment_dates = date_series(expiry, underlying_expiry, freq)
    bpv = basis_point_value(fixed_leg_payment_dates[1:], discount_factors, fixed_leg_payment_dates[0]) # !!! COMPLETE AS APPROPRIATE !!!

    if swaption_type == SwapType.PAYER:
       price =  bpv * (S0 * norm.cdf(d1) - strike * norm.cdf(d2))
       delta = bpv * norm.cdf(d1)
    elif swaption_type == SwapType.RECEIVER:
        price = bpv * (strike * norm.cdf(-d2) - S0 * norm.cdf(-d1))
        delta = bpv * (norm.cdf(d1) - 1)
    else:
        raise ValueError("Invalid swaption type.")

    if compute_delta:
        return price, delta
    else:
        return price


def irs_proxy_duration(
    ref_date: dt.date,
    swap_rate: float,
    fixed_leg_payment_dates: List[dt.date],
    discount_factors: pd.Series,
) -> float:
    """
    Given the specifics of an interest rate swap (IRS), return its rate sensitivity calculated as
    the duration of a fixed coupon bond.

    Parameters:
        ref_date (dt.date): Reference date.
        swap_rate (float): Swap rate.
        fixed_leg_payment_dates (List[dt.date]): Fixed leg payment dates.
        discount_factors (pd.Series): Discount factors.

    Returns:
        (float): Swap duration.
    """

    t0 = ref_date
    dates = list(fixed_leg_payment_dates)

    if not dates:
        return 0.0

    # Accrual fractions for each coupon period using 30E/360.
    deltas = np.array(
        [year_frac_30e_360(prev, cur) for prev, cur in zip([t0] + dates[:-1], dates)],
        dtype=float,
    )

    # Time-to-payment for duration weights using ACT/365.
    t_i_minus_t0 = np.array(
        [year_frac_act_x(t0, cur, 365) for cur in dates],
        dtype=float,
    )

    # Discount factors at each payment date.
    dfs = np.array(
        [
            get_discount_factor_by_zero_rates_linear_interp(
                t0,
                cur,
                discount_factors.index,
                discount_factors.values,
            )
            for cur in dates
        ],
        dtype=float,
    )

    # Fixed coupon bond proxy cash flows: coupon each period and notional at maturity.
    cashflows = swap_rate * deltas
    cashflows[-1] += 1.0

    pv_cashflows = cashflows * dfs
    ib_bond_t0 = np.sum(pv_cashflows)

    if ib_bond_t0 == 0.0:
        return 0.0

    sum_weighted_cf = np.dot(t_i_minus_t0, pv_cashflows)
    return sum_weighted_cf / ib_bond_t0

def basis_point_value(
    fixed_leg_schedule: List[dt.datetime],
    discount_factors: pd.Series,
    settlement_date: dt.datetime | None = None,
) -> float:
    """
    Given a swap fixed leg payment dates and the discount factors, return the basis point value.

    Parameters:
        fixed_leg_schedule (List[dt.datetime]): Fixed leg payment dates.
        discount_factors (pd.Series): Discount factors.
        settlement_date (dt.datetime | None): Settlement date, default to None, i.e. to today.
            Needed in case of forward starting swaps.

    Returns:
        float: Basis point value.
    """

    dates = list(fixed_leg_schedule)
    if not dates:
        return 0.0

    start_date = settlement_date if settlement_date is not None else discount_factors.index[0]

    # Accrual start/end dates for each fixed coupon period
    accrual_starts = [start_date] + dates[:-1]
    accrual_ends = dates

    # Year fractions (30E/360)
    deltas = np.array(
        [year_frac_30e_360(start, end) for start, end in zip(accrual_starts, accrual_ends)],
        dtype=float,
    )

    # Discount factors at payment dates
    dfs = np.array(
        [
            get_discount_factor_by_zero_rates_linear_interp(
                discount_factors.index[0],
                pay_date,
                discount_factors.index,
                discount_factors.values,
            )
            for pay_date in dates
        ],
        dtype=float,
    )

    # BPV = sum(delta_i * DF_i)
    return np.sum(deltas * dfs)


def swap_par_rate(
    fixed_leg_schedule: List[dt.datetime],
    discount_factors: pd.Series,
    fwd_start_date: dt.datetime | None = None,
) -> float:
    """
    Given a fixed leg payment schedule and the discount factors, return the swap par rate. If a
    forward start date is provided, a forward swap rate is returned.

    Parameters:
        fixed_leg_schedule (List[dt.datetime]): Fixed leg payment dates.
        discount_factors (pd.Series): Discount factors.
        fwd_start_date (dt.datetime | None): Forward start date, default to None.

    Returns:
        float: Swap par rate.
    """

    # Compute the discount factor at the swap start date.
    # For a spot-starting swap, the start date is today and the discount factor is 1.
    # For a forward-starting swap, interpolate the discount factor at the forward start date.
    if fwd_start_date is None:
        discount_factor_t0 = 1.0
    else:
        discount_factor_t0 = get_discount_factor_by_zero_rates_linear_interp(
            discount_factors.index[0],
            fwd_start_date,
            discount_factors.index,
            discount_factors.values
        )

    # Compute the discount factor at the final maturity date of the swap.
    discount_factor_tN = get_discount_factor_by_zero_rates_linear_interp(
        discount_factors.index[0],
        fixed_leg_schedule[-1],
        discount_factors.index,
        discount_factors.values,
    )

    # Compute the fixed-leg annuity / BPV.
    # If the swap is forward-starting, use the forward start date as the beginning
    # of the first accrual period.
    bpv = basis_point_value(
        fixed_leg_schedule,
        discount_factors,
        fwd_start_date
    )

    # In a single-curve framework, the floating leg present value is equal to
    # the discount factor at the start date minus the discount factor at maturity.
    float_leg = discount_factor_t0 - discount_factor_tN

    # The par swap rate is the rate that makes fixed leg PV equal to floating leg PV.
    return float_leg / bpv

def swap_mtm(
    swap_rate: float,
    fixed_leg_schedule: List[dt.datetime],
    discount_factors: pd.Series,
    swap_type: SwapType = SwapType.PAYER,
) -> float:
    """
    Given a swap rate, a fixed leg payment schedule and the discount factors, return the swap
    mark-to-market.

    Parameters:
        swap_rate (float): Swap rate.
        fixed_leg_schedule (List[dt.datetime]): Fixed leg payment dates.
        discount_factors (pd.Series): Discount factors.
        swap_type (SwapType): Swap type, either 'payer' or 'receiver', default to 'payer'.

    Returns:
        float: Swap mark-to-market.
    """

    # Single curve framework, returns price and basis point value
    bpv = basis_point_value(
        fixed_leg_schedule, 
        discount_factors
    ) 
    P_term = get_discount_factor_by_zero_rates_linear_interp(
        discount_factors.index[0],
        fixed_leg_schedule[-1],
        discount_factors.index,
        discount_factors.values,
    )
    float_leg = 1.0 - P_term
    fixed_leg = swap_rate * bpv

    if swap_type == SwapType.RECEIVER:
        multiplier = -1
    elif swap_type == SwapType.PAYER:
        multiplier = +1
    else:
        raise ValueError("Unknown swap type.")

    return multiplier * (float_leg - fixed_leg)


def build_buckets(
    reference_date: dt.datetime,
    swaps: pd.DataFrame,
) -> tuple[pd.Index, pd.Index, np.ndarray, np.ndarray]:
    """
    Return:
    - pillar_dates: swap maturity dates actually used in bootstrap
    - bucket_dates: the 10Y and 15Y swap dates
    - pillar_times: year fractions of swap pillars from reference_date
    - buckets: numeric bucket locations corresponding to the 10Y and 15Y dates
    """
    # align with bootstrap: first swap excluded
    swap_pillars = swaps.iloc[1:, :]
    pillar_dates = pd.Index(swap_pillars.index).sort_values()

    bucket_dates = pd.Index([
        pillar_dates[8],   # 10Y within swaps.iloc[1:]
        pillar_dates[13],  # 15Y within swaps.iloc[1:]
    ])

    pillar_times = np.array(
        [year_frac_act_x(reference_date, d, 365) for d in pillar_dates],
        dtype=float,
    )

    buckets = np.array(
        [year_frac_act_x(reference_date, d, 365) for d in bucket_dates],
        dtype=float,
    )

    return pillar_dates, bucket_dates, pillar_times, buckets


def build_shocks(
    depo_dates: list,
    futures_dates: list,
    pillar_dates: pd.Index,
    pillar_times: np.ndarray,
    buckets: np.ndarray,
) -> tuple[pd.Series, pd.Series]:
    """
    Return the 10Y and 15Y shoulder shocks on the full market-data index
    used by bootstrap.

    Swap pillars receive the interpolated shoulder shocks.
    """

    # 10Y shoulder
    y_10 = np.array([1e-4, 0.0], dtype=float)

    # 15Y shoulder
    y_15 = np.array([0.0, 1e-4], dtype=float)

    # interpolate on swap pillars
    shock_10_swap_values = np.interp(
        pillar_times,
        buckets,
        y_10,
        left=1e-4,
        right=0.0,
    )

    shock_15_swap_values = np.interp(
        pillar_times,
        buckets,
        y_15,
        left=0.0,
        right=1e-4,
    )

    shock_10_swap = pd.Series(shock_10_swap_values, index=pillar_dates)
    shock_15_swap = pd.Series(shock_15_swap_values, index=pillar_dates)

    # full bootstrap market index
    full_index = pd.Index(
        list(depo_dates)
        + list(futures_dates)
        + list(pillar_dates)
    )

    # initialize full shocks
    shock_10 = pd.Series(1e-4, index=full_index)
    shock_15 = pd.Series(0.0, index=full_index)

    # fill swap part with interpolated shocks
    shock_10.loc[pillar_dates] = shock_10_swap.values
    shock_15.loc[pillar_dates] = shock_15_swap.values

    return shock_10, shock_15

