# Azure 24/7 Peak-Time Uploader Setup

## 1. Local One-Time OAuth Setup (Laptop)
1. Google Cloud Console -> Enable **YouTube Data API v3** -> Create **OAuth 2.0 Client ID (Desktop App)** -> Download JSON as `azure/client_secrets.json`.
2. Generate `azure/youtube_token.json`:
   ```bash
   conda activate train_detection
   python azure/auth_youtube.py
   ```
3. Copy `azure/youtube_token.json` to your Azure VM (`~/viral-clipper/azure/youtube_token.json`).

## 2. Azure 1GB VM Setup
Copy the `azure/` folder and `.env` (or IG/YouTube config) to `~/viral-clipper/` on the Azure VM, then run:
```bash
chmod +x ~/viral-clipper/azure/setup_cron.sh
~/viral-clipper/azure/setup_cron.sh
```
This installs minimal dependencies (no PyTorch/OpenCV/Whisper needed on the 1GB VM!) and schedules US/UK peak-time uploads:
- `15:00 UTC` (8:30 PM Sri Lanka / 10:00 AM EST / 3:00 PM UK)
- `18:00 UTC` (11:30 PM Sri Lanka / 1:00 PM EST / 6:00 PM UK)
- `22:30 UTC` (4:00 AM Sri Lanka / 5:30 PM EST / 10:30 PM UK)

## 3. Sync Ready Clips From Laptop
```bash
python -m src.sync --dry-run   # Preview commands
python -m src.sync             # Push output/*.mp4 + .json -> Azure ~/queue/
```

