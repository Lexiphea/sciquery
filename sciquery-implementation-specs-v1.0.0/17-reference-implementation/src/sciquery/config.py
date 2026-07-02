from __future__ import annotations

from functools import lru_cache
from ipaddress import ip_address
from urllib.parse import urlparse

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SCIQUERY_", env_file=".env", extra="ignore", case_sensitive=False
    )

    environment: str = "dev"
    log_level: str = "INFO"
    auth_enabled: bool = False
    api_token: SecretStr | None = None
    admin_token: SecretStr | None = None
    database_url: str = "postgresql+psycopg://sciquery:sciquery@localhost:5432/sciquery"
    redis_url: str = "redis://localhost:6379/0"
    object_endpoint: str = "http://localhost:9000"
    object_access_key: SecretStr | None = None
    object_secret_key: SecretStr | None = None
    grobid_url: str = "http://localhost:8070"
    search_default_mode: str = "balanced"
    synthesis_provider: str = "fake"
    agent_gateway_url: str = "http://127.0.0.1:8787"
    agent_gateway_token: SecretStr | None = None
    query_retention: str = "hash_only"
    arxiv_user_agent: str = "SciQuery/0.1 (contact: replace@example.edu)"
    arxiv_min_interval_seconds: float = Field(default=3.0, ge=3.0)
    arxiv_max_connections: int = Field(default=1, ge=1, le=1)
    request_body_limit_bytes: int = Field(default=2_000_000, ge=1024, le=10_000_000)

    @model_validator(mode="after")
    def validate_security_boundary(self) -> "Settings":
        if self.auth_enabled and self.api_token is None:
            raise ValueError("api_token is required when auth_enabled=true")
        if self.synthesis_provider == "pi_acp_subscription":
            if self.environment.lower() in {"prod", "production"}:
                raise ValueError("personal Pi/ChatGPT subscription provider is forbidden in production")
            parsed = urlparse(self.agent_gateway_url)
            host = parsed.hostname
            if not host:
                raise ValueError("agent_gateway_url must include a host")
            private = host in {"localhost", "host.docker.internal"}
            if not private:
                try:
                    private = ip_address(host).is_private or ip_address(host).is_loopback
                except ValueError:
                    private = False
            if not private:
                raise ValueError("Pi/ACP gateway must use loopback or a private IP")
            if self.agent_gateway_token is None:
                raise ValueError("agent_gateway_token is required for Pi/ACP")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
