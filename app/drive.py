"""Read-only access to Google Drive (desktop app OAuth)."""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from .config import settings

log = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_MIME = "application/vnd.google-apps.folder"
FIELDS = "nextPageToken, files(id, name, mimeType, md5Checksum, size, modifiedTime, webViewLink, imageMediaMetadata(width, height))"


@dataclass
class DriveImage:
    id: str
    name: str
    mime_type: str
    path: str
    md5: str | None
    size: int | None
    modified: str | None
    link: str | None


def get_service():
    creds = None
    token = settings.google_token_file
    if token.exists():
        creds = Credentials.from_authorized_user_file(str(token), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not settings.google_credentials_file.exists():
                raise FileNotFoundError(
                    f"{settings.google_credentials_file} not found. "
                    "Follow the Google Drive section of the README to create the OAuth credentials."
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(settings.google_credentials_file), SCOPES
            )
            creds = flow.run_local_server(port=0)
        token.parent.mkdir(parents=True, exist_ok=True)
        token.write_text(creds.to_json())
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def list_images(service, folder_id: str, recursive: bool = True, path: str = "") -> Iterator[DriveImage]:
    """List the images in a folder (and its subfolders, if recursive=True)."""
    query = (
        f"'{folder_id}' in parents and trashed = false and "
        f"(mimeType contains 'image/' or mimeType = '{FOLDER_MIME}')"
    )
    page_token = None
    while True:
        resp = (
            service.files()
            .list(
                q=query,
                fields=FIELDS,
                pageSize=200,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        for f in resp.get("files", []):
            if f["mimeType"] == FOLDER_MIME:
                if recursive:
                    yield from list_images(service, f["id"], True, f"{path}{f['name']}/")
                continue
            yield DriveImage(
                id=f["id"],
                name=f["name"],
                mime_type=f["mimeType"],
                path=f"{path}{f['name']}",
                md5=f.get("md5Checksum"),
                size=int(f["size"]) if f.get("size") else None,
                modified=f.get("modifiedTime"),
                link=f.get("webViewLink"),
            )
        page_token = resp.get("nextPageToken")
        if not page_token:
            break


def download(service, file_id: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    buf = io.FileIO(dest, "wb")
    try:
        downloader = MediaIoBaseDownload(buf, request, chunksize=8 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    finally:
        buf.close()
    return dest
