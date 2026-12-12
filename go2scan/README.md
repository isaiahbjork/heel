# go2scan: phone scan, phone-to-dog alignment, go-to

Contract: docs/PROTOCOL.md "Phone scan, alignment, go-to".

- Hub side: `go2hub/phonescan.py` (frames, tag solve, multi-spot refine, ICP, come-to-me), hooks in `go2hub/server.py` (lite scan socket, phone_align, phone goals, phone prior frames to the planner), sim dog `go2hub/simlink.py` (`python -m go2hub --sim <world.json>`, `POST /sim/box`, `GET /sim/status`).
- App side: `ios/Sources/Scan/` (`ScanModeView(hub:)`), Simulator self-tests `GO2SCANTEST=tag|flow` (fake phone when ARKit world tracking is missing, or `GO2SCANFAKE=1`).
- `tag/`: print-ready tag PDF + generator.
- `sim_obstacle_check.py`: DimOS + hub on the sim dog, a box dropped on the route mid-run (`--phone` = synthetic phone tag alignment + phone scan as the prior; `--no-brake`). Writes results to `go2scan/docs/`.
- Tests: `.venv-cam/bin/python -m pytest -q go2hub/tests` (test_phonescan, test_phone_ws, test_sim_obstacle).
