# NeuroSense AI — development log

## Milestone 0: software environment
- [ ] Install VS Code, Python 3.11, Git, PostgreSQL 17, Docker Desktop
- [ ] Create Python virtual environment and install dependencies
- [ ] Start FastAPI health endpoint
- [ ] Verify webcam access
- [ ] Build/upload ESP32-C3 serial test
- [ ] Create centralized PostgreSQL schema
- [ ] Start Citus coordinator and two workers
- [ ] Verify two Citus workers are registered

## Next milestones
1. Confirm exact ESP32-C3 Super Mini pinout and MAX30102 breakout labels.
2. Add I2C scanner, then MAX30102 data acquisition.
3. Add Wi-Fi transfer from ESP32 to FastAPI.
4. Add full-body pose landmarks using MediaPipe Pose Landmarker.
5. Define time-window feature records and database ingestion.
6. Implement Citus sharding, co-location, reference tables and benchmark queries.
7. Build dashboard and compare centralized vs distributed query performance.

Record date, test, screenshot filename, result and issue for each milestone.
