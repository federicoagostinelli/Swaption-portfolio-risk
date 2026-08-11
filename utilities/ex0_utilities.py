"""
GROUP 01 - 
Mathematical Engineering - Financial Engineering, FY 2025-2026
Risk Management - Exercise 0: Discount Factors Bootstrap
"""

import numpy as np
import pandas as pd
import datetime as dt
from utilities.date_functions import (
    business_date_offset,
    year_frac_act_x,
    year_frac_30e_360
)
from typing import Iterable, Union, List, Union, Tuple


def from_discount_factors_to_zero_rates(
        dates: Union[List[float], pd.DatetimeIndex],
        discount_factors: Iterable[float],
) -> List[float]:
    """
    Compute the zero rates from the discount factors.

    Parameters:
        dates (Union[List[float], pd.DatetimeIndex]): List of year fractions or dates.
        discount_factors (Iterable[float]): List of discount factors.

    Returns:
        List[float]: List of zero rates.
    """

    effDates, effDf = dates, discount_factors

    if isinstance(effDates, pd.DatetimeIndex):
        T = np.array([
            year_frac_act_x(effDates[0], effDates[i], 365)
            for i in range(1, len(effDates))
        ])
    else:
        T = np.array([
            effDates[i]
            for i in range(1, len(effDates))
        ])      
    effDf = effDf[1:]
    zero_rates = -np.log(effDf) / T

    return list(zero_rates)


def get_discount_factor_by_zero_rates_linear_interp(
        reference_date: Union[dt.datetime, pd.Timestamp],
        interp_date: Union[dt.datetime, pd.Timestamp],
        dates: Union[List[dt.datetime], pd.DatetimeIndex],
        discount_factors: Iterable[float],
) -> float:
    """
    Given a list of discount factors, return the discount factor at a given date by linear
    interpolation or extrapolation on zero rates.

    Parameters:
        reference_date (Union[dt.datetime, pd.Timestamp]): Reference date.
        interp_date (Union[dt.datetime, pd.Timestamp]): Date at which the discount factor is
            interpolated.
        dates (Union[List[dt.datetime], pd.DatetimeIndex]): List of dates.
        discount_factors (Iterable[float]): List of discount factors.

    Returns:
        float: Discount factor at the interpolated date.
    """

    if len(dates) != len(discount_factors):
        raise ValueError("Dates and discount factors must have the same length.")
    if len(dates) < 2:
        raise ValueError("At least two dates are required for linear interpolation/extrapolation.")

    dates = list(dates)
    discount_factors = np.asarray(list(discount_factors), dtype=float)

    # sort nodes chronologically
    order = np.argsort(pd.to_datetime(dates))
    dates = [dates[i] for i in order]
    discount_factors = discount_factors[order]

    # compute year fractions from the reference date
    T = [year_frac_act_x(reference_date, d, 365) for d in dates]
    T = np.array(T)

    # include the reference-date node if not already present
    if T[0] != 0:
        T = np.insert(T, 0, 0.0)
        discount_factors = np.insert(discount_factors, 0, 1.0)

    # convert discount factors into zero rates
    zero_rates = from_discount_factors_to_zero_rates(T, discount_factors)
    T_nodes = T[1:]
    T_target = year_frac_act_x(reference_date, interp_date, 365)

    # linear interpolation / extrapolation on zero rates
    if T_target <= T_nodes[0]:
        z1, z2 = zero_rates[0], zero_rates[1]
        t1, t2 = T_nodes[0], T_nodes[1]
        interp_zero_rate = z1 + (z2 - z1) * (T_target - t1) / (t2 - t1)
    elif T_target >= T_nodes[-1]:
        z1, z2 = zero_rates[-2], zero_rates[-1]
        t1, t2 = T_nodes[-2], T_nodes[-1]
        interp_zero_rate = z2 + (z2 - z1) * (T_target - t2) / (t2 - t1)
    else:
        interp_zero_rate = np.interp(T_target, T_nodes, zero_rates)

    # convert zero rate into discount factor
    discount = np.exp(-interp_zero_rate * T_target)

    return float(discount)


def bootstrap(
    reference_date: dt.datetime,
    depo: pd.DataFrame,
    futures: pd.DataFrame,
    swaps: pd.DataFrame,
    shock: float | pd.Series = 0.0,
) -> tuple[pd.Series, pd.Series]:
    """
    Bootstrap the discount factors from the given bid/ask market data. Deposit rates are used until
    the first future settlement date (included), futures rates are used until the 2y-swap settlement.

    Parameters:
        reference_date (dt.datetime): Reference date.
        depo (pd.DataFrame): Deposit rates.
        futures (pd.DataFrame): Futures rates.
        swaps (pd.DataFrame): Swaps rates.
        shock (Union[float, pd.Series]): Parallel shift to apply to the market rates, default to
            zero.

    Returns:
        pd.Series: Discount factors.
        pd.Series: Zero rates.
    """

    # initialize the list of dates and discounts
    termDates, discounts = [reference_date], [1.0]

    #### DEPOS
    
    # We select the first 3 deposit rates, which correspond to the 1W, 1M and 3M maturities, 
    # which are the ones needed before the first future settlement date. 
    # The rest of the deposit rates are not needed for the bootstrap,
    # since they are beyond the first future settlement date.
    
    depoDates = depo.index[0:3].to_list()    # write the correct condition to filter the dates and depo data needed
    depoRates = depo.loc[depoDates].mean(axis=1).values

    # needed for the bumped bootstrap: if shock is a float, shift all the mkt data by that number, otherwise for each pillar its value
    depoRates = depoRates + (shock if isinstance(shock, float) else shock[depoDates].values)
    
    # convert rate L(t0,ti) to discount B(t0,ti) and append the results to the current list of dates and discounts
    depoYearFracs = np.array([
        year_frac_act_x(reference_date, d, 360) for d in depoDates
    ], dtype=float)
    depoDiscounts = (1 / (1 + depoRates * depoYearFracs)).tolist()
    termDates += depoDates
    discounts += depoDiscounts
    
    #### FUTURES

    # We select the first 7 futures, which correspond to the 3M, 6M, 9M, 1Y, 15M, 18M and 21M maturities,
    # according to what said in class.

    futures_of_interest = futures.iloc[0:7, :]  # first futures needed before the 2Y swap area
    fut_rates = futures_of_interest[["BID", "ASK"]].mean(axis=1).values
    fut_expiry = pd.Index(futures_of_interest["Expiry"])
    fut_rates = fut_rates + (
        shock if isinstance(shock, float) else shock.loc[fut_expiry].values
    )
    fut_settle = futures_of_interest.iloc[:, 2].to_list()
    fut_expiry = futures_of_interest.iloc[:, 3].to_list()

    for i in range(len(fut_settle)):
        start_date = fut_settle[i]
        end_date = fut_expiry[i]
        rate = fut_rates[i]

        # recover DF(t0, start_date): exact node if available, otherwise interpolate/extrapolate
        df_start = get_discount_factor_by_zero_rates_linear_interp(
            reference_date,
            start_date,
            termDates,
            discounts,
        )

        # future rate applies on the forward period [start_date, end_date]
        df_end = df_start / (1 + rate * year_frac_act_x(start_date, end_date, 360))

        termDates.append(end_date)
        discounts.append(df_end)  
   
    #### SWAPS

    # We use swaps from the second one onward: the 1Y point is already covered by deposits/futures
    swaps_of_interest = swaps.iloc[1:, :]
    swapRates = swaps_of_interest.mean(axis=1).values + ( shock if isinstance(shock, float) else shock[swaps_of_interest.index].values )

    for idx, swapDate in enumerate(swaps_of_interest.index):
        rate = swapRates[idx]

        # fixed-leg payment dates: annual coupons from reference date up to swap maturity
        coupon_dates = []
        years = 1
        while True:
            coupon_date = business_date_offset(reference_date, year_offset=years)
            coupon_dates.append(coupon_date)
            if pd.Timestamp(coupon_date) >= pd.Timestamp(swapDate):
                break
            years += 1

        # if the last generated coupon date goes beyond maturity, replace it with the actual swap maturity
        coupon_dates[-1] = swapDate

        # present value of all fixed coupons except the last one
        pv_fixed_known = 0.0
        prev_date = reference_date
        for pay_date in coupon_dates[:-1]:
            delta = year_frac_30e_360(prev_date, pay_date)
            df_pay = get_discount_factor_by_zero_rates_linear_interp(
                reference_date,
                pay_date,
                termDates,
                discounts,
            )
            pv_fixed_known += delta * df_pay
            prev_date = pay_date

        # solve for the discount factor at swap maturity from the par-swap condition
        delta_last = year_frac_30e_360(prev_date, coupon_dates[-1])
        df = (1.0 - rate * pv_fixed_known) / (1.0 + rate * delta_last)

        termDates.append(swapDate)
        discounts.append(df)

    discount_factors = pd.Series(index=termDates, data=discounts)
    zero = from_discount_factors_to_zero_rates(discount_factors.index, discount_factors.values)
    zero_rates = pd.Series(index=termDates[1:], data=zero)
    return discount_factors, zero_rates
