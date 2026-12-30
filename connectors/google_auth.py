"""Google credentials: service account, OAuth (desktop client) or ADC.

First time OAuth login:  python -m connectors.google_auth
"""
from __future__ import annotations

from config import Settings, get_settings
from connectors.base import AuthError

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


def load_credentials(settings: Settings, interactive: bool = False):
    mode = settings.google_auth_mode
    if mode in ("auto", "service_account") and settings.google_service_account_file.is_file():
        from google.oauth2 import service_account

        return service_account.Credentials.from_service_account_file(
            str(settings.google_service_account_file), scopes=SCOPES
        )
    if mode == "service_account":
        raise AuthError(f"Service account file not found: {settings.google_service_account_file}")
    if mode in ("auto", "oauth"):
        return _oauth(settings, interactive)
    if mode == "adc":
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError

        try:
            creds, _ = google.auth.default(scopes=SCOPES)
            return creds
        except DefaultCredentialsError as e:
            raise AuthError(f"No application default credentials: {e}") from e
    raise AuthError(f"Unknown GOOGLE_AUTH_MODE: {mode}")


def _oauth(settings: Settings, interactive: bool):
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    token = settings.google_oauth_token_file
    if token.is_file():
        creds = Credentials.from_authorized_user_file(str(token), SCOPES)
        if creds.valid:
            return creds
        if creds.refresh_token:
            try:
                creds.refresh(Request())
                token.write_text(creds.to_json())
                return creds
            except RefreshError:
                pass  # revoked or expired, a new login is needed
    if not interactive:
        raise AuthError(
            "Google Drive is not connected. Run `python -m connectors.google_auth` once to log in, "
            "or put a service account key at " + str(settings.google_service_account_file)
        )
    client = settings.google_oauth_client_file
    if not client.is_file():
        raise AuthError(f"OAuth client file not found: {client}. The README explains how to create it.")
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = InstalledAppFlow.from_client_secrets_file(str(client), SCOPES).run_local_server(port=0)
    token.parent.mkdir(parents=True, exist_ok=True)
    token.touch(mode=0o600, exist_ok=True)
    token.write_text(creds.to_json())
    return creds


if __name__ == "__main__":
    s = get_settings()
    try:
        load_credentials(s, interactive=True)
    except AuthError as e:
        raise SystemExit(str(e))
    print("Connected. Token saved to", s.google_oauth_token_file)
