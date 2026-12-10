"""Settings, read once from the environment (and `.env` in development)."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# The clinic works in one time zone. Opening hours are stored as local wall-clock times and every slot is computed
# here, so daylight-saving changes move the UTC times, never the local ones.
CLINIC_TZ = ZoneInfo("America/New_York")
CLINIC_NAME = "Harbor Family Clinic"
CLINIC_PHONE = "(555) 010-0100"

SLOT_MINUTES = 15
"""Every appointment starts on a 15-minute boundary, local time."""


_PLACEHOLDER = re.compile(r"change[-_ ]?me|replace[-_ ]?me|example|placeholder|secret-here|^x+$", re.IGNORECASE)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: SecretStr = Field(description="Postgres URL for the runtime role (clinic_app).")
    signing_secret: SecretStr = Field(
        description="Signs patient verification references and seals MCP request state. At least 32 characters."
    )

    transport: Literal["http", "stdio"] = "http"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    public_url: str = Field(default="http://localhost:8000", description="The URL clients use, for Host checks.")
    allowed_hosts: Annotated[list[str], NoDecode] = Field(default_factory=list)
    allowed_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    api_key: SecretStr | None = Field(default=None, description="stdio only: the API key the local process acts as.")

    hold_minutes: int = Field(default=10, ge=1, le=60)
    verification_minutes: int = Field(default=15, ge=1, le=60)
    booking_horizon_days: int = Field(default=60, ge=1, le=365)
    min_lead_minutes: int = Field(default=60, ge=0, le=24 * 60)
    calls_per_minute: int = Field(default=120, ge=1)

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str | None = Field(default=None, description="Where fastembed keeps the model files.")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("signing_secret")
    @classmethod
    def _strong_enough(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value()
        if len(secret) < 32:
            raise ValueError("SIGNING_SECRET must be at least 32 characters (scripts/init-env.sh makes one).")
        # A value copied from documentation would let anyone with an API key forge patient references.
        if _PLACEHOLDER.search(secret) or len(set(secret)) < 12:
            raise ValueError("SIGNING_SECRET looks like a placeholder; use a random value (scripts/init-env.sh).")
        return value

    @field_validator("allowed_hosts", "allowed_origins", mode="before")
    @classmethod
    def _csv(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @property
    def hold_ttl(self) -> timedelta:
        return timedelta(minutes=self.hold_minutes)

    @property
    def verification_ttl(self) -> timedelta:
        return timedelta(minutes=self.verification_minutes)
