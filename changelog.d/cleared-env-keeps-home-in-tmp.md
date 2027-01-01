- Tests: tests that clear the whole environment no longer read the real `~/.config/prometheus/env` of whoever runs
  the suite. Clearing it removed `HOME` as well, so `Path.home()` came from the account's real home folder, and the
  doctor's cloud-keys check in `TestDoctorCloudKeys` (and one OpenRouter test) read the real env file. On a machine
  with provider keys set, `test_lists_all_six_services_without_values` failed. Only "set" or "not set" was ever
  shown, never a value. Those tests now use a `cleared_env` fixture, which keeps `HOME` and the env file in the
  test's temporary folder. A guard in `tests/conftest.py` fails any test that opens the real env file, or resolves
  its path. It found one more: `test_approval_channel_gap.py` unset the env-file override but kept the real `HOME`,
  so one of its tests read the real file's API token entry; its tests now have a home folder of their own.
