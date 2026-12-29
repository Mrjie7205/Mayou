"""Canonical production account and device identity."""
from __future__ import annotations

from typing import Any


DEVICE_ACCOUNTS = {
    "V1-4": "Maxie",
    "V1-5": "MAX",
    "V1-6": "Jensen",
    "V1-7": "ZOE",
}
PRODUCTION_STRATEGY_DEVICE = "V1-5"
PRODUCTION_STRATEGY_ACCOUNT = DEVICE_ACCOUNTS[PRODUCTION_STRATEGY_DEVICE]
PRODUCT_NAME = "Mayou"


def account_context(target_device: str) -> dict[str, Any]:
    """Return a stable identity payload for UI and audit artifacts."""
    account = DEVICE_ACCOUNTS.get(target_device, "unknown")
    is_strategy_account = target_device == PRODUCTION_STRATEGY_DEVICE
    return {
        "schema": "mayou.account-context.v1",
        "product": PRODUCT_NAME,
        "target_device": target_device,
        "account": account,
        "role": "strategy" if is_strategy_account else "baseline",
        "production_strategy_account": PRODUCTION_STRATEGY_ACCOUNT,
        "production_strategy_device": PRODUCTION_STRATEGY_DEVICE,
        "identity_verified": is_strategy_account
        and account == PRODUCTION_STRATEGY_ACCOUNT,
    }
