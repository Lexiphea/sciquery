from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from sciquery.application.services import SciQueryServices
from sciquery.config import Settings, get_settings


def get_services(request: Request) -> SciQueryServices:
    return request.app.state.services


def require_api_token(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    if not settings.auth_enabled:
        return
    expected = settings.api_token.get_secret_value() if settings.api_token else ""
    supplied = ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not expected or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="AUTH_REQUIRED")


ServicesDep = Annotated[SciQueryServices, Depends(get_services)]
AuthDep = Annotated[None, Depends(require_api_token)]
