"""The normal app without Google login, for use with tests.fake_drive."""
import requests

from api.main import create_app
from connectors.google_drive import GoogleDriveConnector

app = create_app(connector_factory=lambda s: GoogleDriveConnector(s.drive_folder_id, requests.Session, s.drive_api_base))
