# Security Policy

## Scope & Architecture Security
- **Local-only inference & storage**: Models, datasets, and SQLite audit logs (`data/`) remain local and excluded from Git via `.gitignore`.
- **Loopback video stream**: The live MJPEG worker binds strictly to `127.0.0.1` on an ephemeral port (no external network binding).
- **Hardware serial isolation**: ESP32 USB serial commands use strict token matching (`PASS`, `FAIL`, `PING`, `TRIGGER`, `SPEED:`) with watchdog failsafes (`4000 ms`) and never execute host shell commands.
- **No secrets in source control**: `.env`, API keys, certificates, and credentials are blocked in `.gitignore`. Only `.env.example` is tracked as a template.

## Reporting Issues
If you discover a security concern or accidental secret exposure in this repository, please open a private report with the repository maintainer (`@harshjaveri`) rather than posting sensitive logs publicly.
