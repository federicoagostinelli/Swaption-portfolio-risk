import pandas as pd
from utilities.date_functions import (
    business_date_offset,
    date_series,
)
from utilities.ex1_utilities import swap_mtm, swap_par_rate, irs_proxy_duration

class interest_rate_swap:
    """
    Plain-vanilla fixed-for-floating interest rate swap.

    Attributes
    ----------
    settlement_date : datetime
        Start date of the swap.
    maturity_years : int
        Years to maturity.
    fixed_leg_freq : int
        Number of fixed coupon payments per year.
    swap_type : str
        'payer' or 'receiver' (fixed leg perspective).
    notional : float
        Swap notional.
    fixed_rate : float | None
        Fixed coupon rate; set later via `set_at_par` if None.
    """
    def __init__(self, settlement_date, maturity_years, fixed_leg_freq, swap_type, notional, fixed_rate=None):
        self.settlement_date = settlement_date
        self.maturity_years = maturity_years
        self.fixed_leg_freq = fixed_leg_freq
        self.swap_type = swap_type
        self.notional = notional
        self.fixed_rate = fixed_rate

        self.expiry = business_date_offset(
            self.settlement_date,
            year_offset=self.maturity_years,
        )

        self.fixed_leg_payment_dates = date_series(
            self.settlement_date,
            self.expiry,
            self.fixed_leg_freq,
        )[1:]

    def par_rate(self, discount_factors):
        """Return the par fixed rate consistent with the provided discount curve."""
        return swap_par_rate(
            self.fixed_leg_payment_dates,
            discount_factors,
            self.settlement_date,
        )
    
    def set_at_par(self, discount_factors: pd.Series):
        """Set `fixed_rate` to the par rate implied by the discount curve."""
        self.fixed_rate = self.par_rate(discount_factors)

    def mtm(self, discount_factors):
        """
        Mark-to-market of the swap given a discount curve.

        Raises
        ------
        ValueError
            If `fixed_rate` is not set.
        """
        if self.fixed_rate is None:
            raise ValueError("fixed_rate is not set. Call set_at_par(...) first or pass fixed_rate in the constructor.")

        return swap_mtm(
            self.fixed_rate,
            self.fixed_leg_payment_dates,
            discount_factors,
            swap_type=self.swap_type,
        )
    
    def proxy_duration(self, discount_factors):
        """
        First-order rate sensitivity (duration proxy) using fixed-leg bond approximation.

        Raises
        ------
        ValueError
            If `fixed_rate` is not set.
        """
        if self.fixed_rate is None:
            raise ValueError("fixed_rate is not set. Call set_at_par(...) first or pass fixed_rate in the constructor.")

        return irs_proxy_duration(
            self.settlement_date,
            self.fixed_rate,
            self.fixed_leg_payment_dates,
            discount_factors,
        )
