- Tests: the unattended-approval tests wait for the approval request to appear (up to 5 s) instead of a fixed
  20–30 ms sleep, which failed on slow CI runners. A sample path in the approval-prompt test is now generic.
