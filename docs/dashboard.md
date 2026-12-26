# Testing interface
- Launch the local application with Start_Dashboard.bat on Windows or Start_Dashboard.sh on Linux/macOS.
- Review authorization and click the in-app German setup button. Local setup uses the exact pinned, hash-verified original donor dataset and Qwen 0.6B weights.
- Choose language, authorized speaker, model(s) and duration; 10/30 seconds are the original primary conditions, 5/15/20 seconds exploratory. Do not mix total recording and active speech durations.
- Select Run test. New synthesis, playback, scoring and CSV export appear inline. No previous experiments or results are loaded.
- Other local models require installed compatible dependencies and private runtime config; English requires reviewed speaker authorization and separate evaluation audio.
- On a public hosted server, live processing and playback remain disabled because donor scope does not authorize third-party upload or publication. Never enable the local flag on a public server.
