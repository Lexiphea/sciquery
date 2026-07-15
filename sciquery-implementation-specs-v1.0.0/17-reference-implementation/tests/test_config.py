from __future__ import annotations

import pytest
from pydantic import ValidationError

from sciquery.config import Settings


def test_arxiv_throttle_cannot_be_lowered() -> None:
    with pytest.raises(ValidationError):
        Settings(arxiv_min_interval_seconds=2.9)


def test_personal_subscription_provider_forbidden_in_production() -> None:
    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            synthesis_provider="pi_acp_subscription",
            agent_gateway_token="not-a-real-token",
        )


def test_personal_provider_requires_private_gateway() -> None:
    with pytest.raises(ValidationError):
        Settings(
            environment="dev",
            synthesis_provider="pi_acp_subscription",
            agent_gateway_url="https://public.example.com",
            agent_gateway_token="not-a-real-token",
        )
