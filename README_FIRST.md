# NeuroSense AI — starter workspace

This is the first software setup milestone: ESP32-C3 PlatformIO serial test, Python API, webcam check, centralized PostgreSQL schema, and a Citus coordinator with two workers.

## Windows setup order

### Install
1. VS Code: https://code.visualstudio.com/
2. Python 3.11 64-bit: https://www.python.org/downloads/ (enable Add Python to PATH)
3. Git: https://git-scm.com/downloads
4. PostgreSQL 17 for Windows: https://www.postgresql.org/download/windows/ (include pgAdmin 4)
5. Docker Desktop: https://www.docker.com/products/docker-desktop/

In VS Code install extensions: Python (Microsoft), Pylance (Microsoft), PlatformIO IDE.

### Open and prepare Python
Extract this ZIP to `C:\Projects\NeuroSense_Starter`, then VS Code → File → Open Folder.
Open PowerShell terminal in the project root:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Run the backend
```powershell
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs. Expected status: `ok`.

### Check webcam
In a second terminal, activate `.venv`, then:
```powershell
python backend\tools\camera_test.py
```
Press `q` in the camera window to close. This only tests camera access; full-body pose estimation comes next.

### Centralized PostgreSQL
Install PostgreSQL 17 and remember the password for user `postgres`. In pgAdmin:
1. Connect to local PostgreSQL.
2. Create database `neurosense_central`.
3. Open Query Tool on it.
4. Run `database/centralized/01_schema.sql`.

### Distributed PostgreSQL / Citus
Start Docker Desktop. In project root:
```powershell
Copy-Item database\citus\.env.example database\citus\.env
```
Edit `database\citus\.env` and change `POSTGRES_PASSWORD` to a private local password. Then:
```powershell
cd database\citus
docker compose up -d
docker compose ps
```
Wait for coordinator and both workers to become healthy. Verify:
```powershell
docker exec -it neurosense-coordinator psql -U postgres -d neurosense_distributed
```
At the `psql` prompt:
```sql
SELECT * FROM citus_get_active_worker_nodes();
SELECT citus_version();
```
Expected: two registered workers. Stop while preserving data with `docker compose stop`; resume with `docker compose start`. Avoid `docker compose down -v` unless you intend to delete the database volumes.

### ESP32-C3 firmware check
1. Connect the ESP32-C3 Super Mini using a USB data cable.
2. Open `firmware/esp32c3` in VS Code (or open the whole workspace and use PlatformIO).
3. Build with PlatformIO checkmark (✓), upload with arrow (→), then open Serial Monitor at 115200 baud.
4. Expected message: `NeuroSense ESP32-C3 firmware is running`.

This first firmware only confirms board/USB/serial setup. Do not connect MAX30102 yet: confirm the exact breakout pin labels, supply-voltage requirements and Super Mini pinout first. The I²C pins will be set after that verification.

## First evidence to show your instructor
- Organized VS Code workspace
- FastAPI `/health` page working
- Webcam test window opening
- ESP32-C3 serial output
- Central PostgreSQL database/schema created
- Citus query showing coordinator + two workers

These are setup milestones, not a claim that the final stress-detection model is complete.
