# src/offer_engine.py

from typing import Dict, Optional


# -------------------------------------------------
# Configurable business thresholds
# -------------------------------------------------
RISK_THRESHOLDS = {
    "short_term_high": 0.7,
    "long_term_high": 0.5
}

MAX_OFFERS_PER_MONTH = 1


# -------------------------------------------------
# Offer catalog (business-owned)
# -------------------------------------------------
OFFER_CATALOG = {
    "HIGH_VALUE": {
        "type": "PERCENT_DISCOUNT",
        "value": 15,
        "max_cap": 150,
        "reason": "High-value customer retention"
    },
    "MEDIUM_VALUE": {
        "type": "PERCENT_DISCOUNT",
        "value": 10,
        "max_cap": 100,
        "reason": "Encourage repeat purchase"
    },
    "LOW_VALUE": {
        "type": "FREE_DELIVERY",
        "value": None,
        "reason": "Reactivation nudge"
    }
}


# -------------------------------------------------
# Eligibility check
# -------------------------------------------------
def is_eligible_for_offer(
    short_term_risk: float,
    long_term_risk: float,
    offers_received_last_30d: int
) -> bool:
    """
    Check if customer qualifies for an intervention.
    """

    if offers_received_last_30d >= MAX_OFFERS_PER_MONTH:
        return False

    if (
        short_term_risk >= RISK_THRESHOLDS["short_term_high"]
        and long_term_risk >= RISK_THRESHOLDS["long_term_high"]
    ):
        return True

    return False


# -------------------------------------------------
# Offer selection logic
# -------------------------------------------------
def select_offer(
    customer_segment: str
) -> Dict:
    """
    Select offer based on customer value segment.
    """

    return OFFER_CATALOG.get(
        customer_segment,
        OFFER_CATALOG["LOW_VALUE"]
    )


# -------------------------------------------------
# Main offer engine
# -------------------------------------------------
def generate_offer(
    short_term_risk: float,
    long_term_risk: float,
    customer_segment: str,
    offers_received_last_30d: int = 0
) -> Optional[Dict]:
    """
    Generate a retention offer if eligible.
    """

    if not is_eligible_for_offer(
        short_term_risk,
        long_term_risk,
        offers_received_last_30d
    ):
        return None

    offer = select_offer(customer_segment)

    return {
        "offer_type": offer["type"],
        "offer_value": offer["value"],
        "max_cap": offer.get("max_cap"),
        "reason": offer["reason"]
    }
