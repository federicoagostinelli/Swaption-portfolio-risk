import numpy as np
import pandas as pd
import datetime as dt
from enum import Enum
import calendar
from scipy.stats import norm
from typing import Iterable, Union, List, Union, Tuple
import QuantLib as ql
from typing import Union




def year_frac_act_x(t1: dt.datetime, t2: dt.datetime, x: int) -> float:
    """
    Compute the year fraction between two dates using the ACT/x convention.

    Parameters:
        t1 (dt.datetime): First date.
        t2 (dt.datetime): Second date.
        x (int): Number of days in a year.

    Returns:
        float: Year fraction between the two dates.
    """

    return (t2 - t1).days / x



def year_frac_30e_360(t1: dt.datetime, t2: dt.datetime):
    """
    Compute the year fraction between two dates using the 30E/360 convention.

    Parameters:
        t1 (dt.datetime): First date.
        t2 (dt.datetime): Second date.

    Returns:
        float: Year fraction between the two dates.
    """

    Y1, M1, D1 = t1.year, t1.month, min(30, t1.day)
    Y2, M2, D2 = t2.year, t2.month, min(30, t2.day)

    return ((360 * (Y2 - Y1)) + (30 * (M2 - M1)) + (D2 - D1)) / 360


def ql_date(d: Union[dt.date, pd.Timestamp]) -> ql.Date:
    """
    Convert a Python/Pandas date into a QuantLib Date.

    Parameters:
        d (Union[dt.date, pd.Timestamp]): Date to convert.

    Returns:
        ql.Date: Converted QuantLib Date.
    """
    return ql.Date(d.day, d.month, d.year)

def py_date(d: ql.Date) -> dt.date:
    """
    Convert a QuantLib Date into a Python date.

    Parameters:
        d (ql.Date): QuantLib Date to convert.

    Returns:
        dt.date: Converted Python date.
    """
    return dt.date(d.year(), int(d.month()), d.dayOfMonth())


def business_date_offset(
    base_date: Union[dt.date, pd.Timestamp],
    year_offset: int = 0,
    month_offset: int = 0,
    day_offset: int = 0,
) -> Union[dt.date, pd.Timestamp]:
    """
    Return the closest following business date to a reference date after applying the specified offset.

    Parameters:
        base_date (Union[dt.date, pd.Timestamp]): Reference date.
        year_offset (int): Number of years to add.
        month_offset (int): Number of months to add.
        day_offset (int): Number of days to add.

    Returns:
        Union[dt.date, pd.Timestamp]: Closest following business date to ref_date once the specified
            offset is applied.
    """

    # Adjust the year and month
    total_months = base_date.month + month_offset - 1
    year, month = divmod(total_months, 12)
    year += base_date.year + year_offset
    month += 1

    # Adjust the day and handle invalid days
    day = base_date.day
    try:
        adjusted_date = base_date.replace(
            year=year, month=month, day=day
        ) + dt.timedelta(days=day_offset)
    except ValueError:
        # Set to the last valid day of the adjusted month
        last_day_of_month = calendar.monthrange(year, month)[1]
        adjusted_date = base_date.replace(
            year=year, month=month, day=last_day_of_month
        ) + dt.timedelta(days=day_offset)


    # Convert to QuantLib Date for calendar adjustment
    cal = ql.TARGET()
    qld = ql_date(adjusted_date)

    
    # Adjust the date according to the TARGET business calendar.
    # If the date falls on a weekend or holiday, ql.Following moves it
    # to the first subsequent business day.
    qld = cal.adjust(qld, ql.Following)

    # Convert back to Python date
    out = py_date(qld)

    # Convert back to Pandas Timestamp if the input was a Timestamp
    if isinstance(base_date, pd.Timestamp):
        return pd.Timestamp(out)
    return out
