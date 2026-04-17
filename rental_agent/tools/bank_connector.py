"""
Connecteurs bancaires: BNP Paribas Open Banking (DSP2) et Pennylane.
"""
import os
import json
import random
from datetime import date, timedelta
from typing import Optional

import requests


class BNPParibasConnector:
    """BNP Paribas Open Banking API (DSP2/PSD2)."""

    SANDBOX_BASE_URL = "https://api-sandbox.bnpparibas.net"
    PROD_BASE_URL = "https://api.bnpparibas.net"

    def __init__(self):
        self.client_id = os.environ["BNP_CLIENT_ID"]
        self.client_secret = os.environ["BNP_CLIENT_SECRET"]
        self.account_id = os.environ["BNP_ACCOUNT_ID"]
        self.sandbox = os.getenv("BNP_SANDBOX", "true").lower() == "true"
        self.base_url = self.SANDBOX_BASE_URL if self.sandbox else self.PROD_BASE_URL
        self._access_token: Optional[str] = None

    def _get_token(self) -> str:
        url = f"{self.base_url}/oauth/token"
        resp = requests.post(
            url,
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "scope": "aisp",
            },
            timeout=30,
        )
        resp.raise_for_status()
        self._access_token = resp.json()["access_token"]
        return self._access_token

    def get_transactions(self, date_from: str, date_to: str) -> list[dict]:
        token = self._access_token or self._get_token()
        url = (
            f"{self.base_url}/retail-banking/accounts/v1"
            f"/accounts/{self.account_id}/transactions"
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }
        params = {"dateFrom": date_from, "dateTo": date_to, "limit": 200}
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json().get("transactions", [])


class PennylaneConnector:
    """Pennylane accounting API."""

    BASE_URL = "https://app.pennylane.com/api/external/v1"

    def __init__(self):
        self.api_key = os.environ["PENNYLANE_API_KEY"]
        self.company_id = os.getenv("PENNYLANE_COMPANY_ID", "")

    @property
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }

    def get_transactions(self, date_from: str, date_to: str) -> list[dict]:
        url = f"{self.BASE_URL}/transactions"
        params = {
            "filter[date][gte]": date_from,
            "filter[date][lte]": date_to,
            "sort": "-date",
            "page[size]": 200,
        }
        if self.company_id:
            params["filter[company_id]"] = self.company_id
        resp = requests.get(url, headers=self._headers, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data.get("transactions", data.get("data", []))


def _demo_transactions(date_from: str, date_to: str) -> list[dict]:
    """Generate fake transactions for demo/testing purposes."""
    tenants_file = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "tenants.json"
    )
    with open(tenants_file) as f:
        tenants = json.load(f)["tenants"]

    transactions = []
    d_from = date.fromisoformat(date_from)

    for i, tenant in enumerate(tenants):
        total = tenant["rent_amount"] + tenant["charges"]
        payment_day = d_from + timedelta(days=random.randint(0, 10))

        # Simulate different payment scenarios
        if i == 0:
            # Full payment
            amount = total
        elif i == 1:
            # Partial payment (80%)
            amount = round(total * 0.8, 2)
        else:
            # No payment (skip)
            continue

        transactions.append(
            {
                "date": payment_day.isoformat(),
                "amount": amount,
                "label": tenant["bank_reference"],
                "reference": f"TXN-DEMO-{i+1:04d}",
                "source": "demo",
            }
        )

    return transactions


def get_rent_payments(
    date_from: str,
    date_to: str,
    source: str = "bnp",
    min_amount: float = 200.0,
) -> list[dict]:
    """
    Fetch transactions from the bank or accounting tool.

    Args:
        date_from: Start date YYYY-MM-DD
        date_to: End date YYYY-MM-DD
        source: 'bnp', 'pennylane', or 'demo'
        min_amount: Minimum transaction amount to include

    Returns:
        List of transactions with keys: date, amount, label, reference, source
    """
    demo_mode = os.getenv("DEMO_MODE", "false").lower() == "true"
    if demo_mode or source == "demo":
        return _demo_transactions(date_from, date_to)

    transactions = []

    if source == "pennylane":
        connector = PennylaneConnector()
        raw = connector.get_transactions(date_from, date_to)
        for t in raw:
            attrs = t.get("attributes", t)
            amount = float(attrs.get("amount", 0))
            if amount >= min_amount:
                transactions.append(
                    {
                        "date": attrs.get("date", ""),
                        "amount": amount,
                        "label": attrs.get("label", attrs.get("description", "")),
                        "reference": t.get("id", ""),
                        "source": "pennylane",
                    }
                )
    else:
        connector = BNPParibasConnector()
        raw = connector.get_transactions(date_from, date_to)
        for t in raw:
            amount_data = t.get("transactionAmount", {})
            amount = float(amount_data.get("amount", 0))
            if amount >= min_amount:
                transactions.append(
                    {
                        "date": t.get("bookingDate", t.get("valueDate", "")),
                        "amount": amount,
                        "label": t.get(
                            "remittanceInformationUnstructured",
                            t.get("creditorName", ""),
                        ),
                        "reference": t.get("transactionId", ""),
                        "source": "bnp",
                    }
                )

    return transactions
