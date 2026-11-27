from pathlib import Path
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

BASE_DIR = Path(__file__).resolve().parent
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def generate_token(client_secrets_path=BASE_DIR / "client_secrets.json", token_out=BASE_DIR / "youtube_token.json"):
    """Runs local browser OAuth2 consent once and writes reusable refresh token for Azure VM."""
    secrets = Path(client_secrets_path)
    if not secrets.exists():
        raise FileNotFoundError(
            f"Download OAuth Desktop client JSON from Google Cloud Console and save to: {secrets}"
        )

    flow = InstalledAppFlow.from_client_secrets_file(str(secrets), SCOPES)
    creds = flow.run_local_server(port=0)
    Path(token_out).write_text(creds.to_json(), encoding="utf-8")
    print(f"Saved OAuth refresh token -> {token_out}")
    print("Copy this token file securely to your Azure VM ~/viral-clipper/azure/youtube_token.json")


if __name__ == "__main__":
    secrets_arg = sys.argv[1] if len(sys.argv) > 1 else BASE_DIR / "client_secrets.json"
    generate_token(secrets_arg)

