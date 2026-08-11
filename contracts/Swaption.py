from utilities.date_functions import (
    business_date_offset,
    date_series,
)
from utilities.ex1_utilities import swap_par_rate, swaption_price_calculator

class swaption:
    """
    Plain-vanilla European swaption wrapper.

    Attributes
    ----------
    settlement_date : datetime
        Valuation/settlement date of the option.
    maturity_years : int
        Years component of the option expiry.
    maturity_months : int
        Months component of the option expiry.
    tenor_years : int
        Tenor of the underlying forward-starting swap.
    fixed_leg_freq : int
        Number of fixed coupon payments per year on the underlying swap.
    strike : float
        Strike rate of the swaption.
    sigma_black : float
        Black implied volatility.
    swaption_type : str
        "payer" or "receiver".
    notional : float
        Notional of the option payoff.
    """
    def __init__(
        self,
        settlement_date,
        maturity_years, 
        maturity_months, 
        tenor_years,
        fixed_leg_freq, 
        strike,
        sigma_black, 
        swaption_type,
        notional 
    ):
        self.settlement_date = settlement_date
        self.maturity_years = maturity_years
        self.maturity_months = maturity_months
        self.tenor_years = tenor_years
        self.fixed_leg_freq = fixed_leg_freq
        self.strike = strike
        self.sigma_black = sigma_black
        self.swaption_type = swaption_type
        self.notional = notional

        self.expiry = business_date_offset(
            self.settlement_date,
            year_offset=self.maturity_years,
            month_offset=self.maturity_months,
        )
        self.underlying_expiry = business_date_offset(
            self.expiry,
            year_offset=self.tenor_years,
        )
        self.underlying_fixed_leg_schedule = date_series(
            self.expiry,
            self.underlying_expiry,
            self.fixed_leg_freq,
        )

    def forward_swap_rate(self, discount_factors):
        """Return the forward par swap rate implied by the current discount curve."""
        return swap_par_rate(
            self.underlying_fixed_leg_schedule[1:],
            discount_factors,
            self.underlying_fixed_leg_schedule[0],
        )

    def price(self, discount_factors, compute_delta=False):
        """
        Price the swaption via Black, optionally returning delta.

        Parameters
        ----------
        discount_factors : pd.Series
            Discount curve indexed by dates.
        compute_delta : bool, optional
            If True, also return the Black delta.

        Returns
        -------
        float | tuple[float, float]
            Price (and delta if requested).
        """

        # Compute forward swap rate and then price the swaption via Black
        fwd_swap_rate = self.forward_swap_rate(discount_factors)

        return swaption_price_calculator(
            fwd_swap_rate,
            self.strike,
            self.settlement_date,
            self.expiry,
            self.underlying_expiry,
            self.sigma_black,
            self.fixed_leg_freq,
            discount_factors,
            self.swaption_type,
            compute_delta=compute_delta,
        )
