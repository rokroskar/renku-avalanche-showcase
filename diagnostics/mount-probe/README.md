# Data connector mount probe

A tiny diagnostic for where Renku mounts data connectors, compared with what `RENKU_MOUNT_DIR` and
`RENKU_WORKING_DIR` say. It is built from this folder (`context_dir: diagnostics/mount-probe`) and
uses only the Python standard library.

* **As an app**, it serves an HTML report at `/` and JSON at `/report.json`, and also prints the report to the app logs.
* **As a job**, it prints the report to the job logs (Procfile process `probe`, or `python probe.py`).

Set `PROBE_EXPECT` to the connectors' target paths (comma-separated). The verdict then says, for each
connector, whether it is under `RENKU_MOUNT_DIR`, mounted somewhere else (MISMATCH), or missing. It also
notes when `RENKU_MOUNT_DIR` / `RENKU_WORKING_DIR` equal the `renku-variables` buildpack defaults.
