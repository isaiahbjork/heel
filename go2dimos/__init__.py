"""go2dimos: DimOS navigation on the real Go2 through go2hub (contract: docs/PROTOCOL.md, "DimOS planner").

DimOS never opens its own WebRTC link to the dog. It is one more hub WS client (role "planner"):
  hub_link.py     plain-Python hub client (WS state + LiDAR frames, MJPEG video, control/goal/status out)
  connection.py   DimOS side: HubConnection (Go2ConnectionProtocol over hub_link) + HubGO2Connection module
  bridge.py       DimOS module: hub goals/cancels/teleop -> DimOS streams; plan status + path -> hub
  blueprint.py    go2_hub_nav: HubGO2Connection + VoxelGridMapper + CostMapper + ReplanningAStarPlanner
                  + MovementManager + TeleopGuard + HubBridge (no rerun)
  run.py          entry point, --dry-run (plans, never sends move)
  fake_planner.py test-only: a planner that answers goals with a straight path (UI work without DimOS)
"""
