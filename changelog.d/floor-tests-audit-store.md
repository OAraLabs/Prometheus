- Tests: the floor tests (`test_cron_floor.py`, `test_devices_db_floor.py`, `test_pause_floor.py`,
  `test_startup_floor.py`, `test_state_floor_keys_launch.py`, `test_trusted_state_floor.py`) no longer write to the
  audit store of whoever runs the suite. They unset `PROMETHEUS_DATA_DIR` and `PROMETHEUS_CONFIG_DIR` to test the
  default layout, so the gates they built kept their audit store in the real `~/.prometheus/data/security/`, and
  every local run added test decisions to the live `audit.db` and `permission_audit.jsonl`. Those gates now keep
  their audit rows in a temporary folder and judge the same paths as before. Rows that earlier runs added are left
  in place.
