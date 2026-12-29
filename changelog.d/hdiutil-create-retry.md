- Tests: the live macOS mount-floor test tries `hdiutil create` up to three times, a short wait apart, and on failure
  shows hdiutil's own message. On a GitHub macOS runner it can fail for a moment ("Resource busy") before the test
  checks anything.
