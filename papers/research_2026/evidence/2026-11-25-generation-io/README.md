# Initial native-generation storage cohort

All six attempted cells stopped during setup. The runner checked whether
the packed vocabulary head was active immediately after engine load.
Native execution initializes that head lazily on the first generation.
No measured requests ran and none of these cells enters a result.
The replacement cohort uses a fresh protocol and moves this check to
after warmup and after the measured generation.
