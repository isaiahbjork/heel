import Foundation

/// Launch-env self-test (GO2SELFTEST=1, or =pair with GO2CODE=<mock code>, plus GO2HUB=host:port). Drives the same HubClient calls the
/// sticks and buttons make, so mock_hub.log shows the exact messages. It refuses to run unless the
/// hub's /health says dog_ip == "mock" (ios/mock_hub.py) or mode == "replay" (go2hub / go2dimos hubshim
/// with a recorded capture): it can never send motion to a hub that holds the real dog.
/// GO2SELFTEST=safety runs only stop / clear / kill hold (early release, then a full 1.0 s hold).
/// GO2SELFTEST=fall waits for a hub fall (mock --fall-after), tries stand (refused), then Recover.
/// GO2SELFTEST=actions runs the sport-command catalog (contract "Actions catalog"): basics, a trick, a
/// command the replay dog does not implement (3203, greys out), a refused one, a setting, a toggle,
/// a danger command without and with confirm. Sent through HubClient.sendAction, like the chips.
/// GO2SELFTEST=nav runs only the DimOS part (goal, cancel_goal, far goal, goal left running).
/// It stops the moment the app's hub address changes (someone picked another hub mid-test), so no step
/// ever reaches a hub that was not checked.
/// What it does not cover: the touch gestures themselves (Stick -> setStick, long-press -> sendGoal).
enum SelfTest {
    struct HubChanged: Error {}

    @MainActor static func run(_ hub: HubClient, mode: String) async {
        do { try await steps(hub, mode: mode) } catch {
            hub.setStick(left: true, nil); hub.setStick(left: false, nil)
        }
    }

    @MainActor private static func steps(_ hub: HubClient, mode: String) async throws {
        guard let checked = hub.address, let url = checked.url("http", "/health"),
              let (data, _) = try? await URLSession.shared.data(from: url),
              let h = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              h["dog_ip"] as? String == "mock" || h["mode"] as? String == "replay" else { return }
        func wait(_ s: Double) async throws {
            try? await Task.sleep(for: .milliseconds(Int(s * 1000)))
            if hub.address != checked { throw HubChanged() }
        }
        for _ in 0..<25 where !(hub.isConnected && hub.lastStateAt != nil) { try await wait(0.2) }
        // The go2hub replay does not hand control to the first pilot (the mock does): take it when free.
        if hub.state.controller == nil { hub.takeControl() }
        for _ in 0..<50 where !(hub.isController || hub.needsPairing) { try await wait(0.2) }
        if mode == "nav" { try await nav(hub, wait); return }
        if mode == "actions" { try await actions(hub, wait); return }
        if mode == "safety" { try await safety(hub, wait); return }
        if mode == "fall" {
            // Mock run with --fall-after S: wait for the hub's fall, leave the banner up, then Recover.
            hub.action("stand")
            for _ in 0..<300 where !hub.state.fallen { try await wait(0.2) }
            guard hub.state.fallen else { return }
            hub.action("stand"); try await wait(1)                                // hub refuses: fallen
            try await wait(6)
            hub.recover(); try await wait(2)
            return
        }
        if mode == "pair" {
            // Pairing prompt is on screen now (needsPairing). Wrong code, then the right one, then avoid.
            try await wait(4)
            hub.pair(code: "000000"); try await wait(4)
            if let code = ProcessInfo.processInfo.environment["GO2CODE"] { hub.pair(code: code) }
            try await wait(3)
            hub.setAvoid(true); try await wait(3)
        }
        hub.action("stand"); try await wait(1)
        hub.setStick(left: true, CGPoint(x: 0, y: 0.8)); try await wait(2)       // walk forward
        hub.setStick(left: true, CGPoint(x: 0.5, y: 0.8)); try await wait(1)     // forward + turn right
        hub.setStick(left: true, nil); try await wait(1)                          // release: nothing sent
        hub.setStick(left: false, CGPoint(x: -0.7, y: 0)); try await wait(1)     // strafe left
        hub.setStick(left: false, nil); try await wait(1)
        try await safety(hub, wait)
        hub.action("sit"); try await wait(1)
        try await nav(hub, wait)
    }

    /// Stop / clear and the Kill hold, through the same HubClient calls the buttons make.
    @MainActor private static func safety(_ hub: HubClient, _ wait: (Double) async throws -> Void) async throws {
        hub.action("stand"); try await wait(1)
        hub.stop(); try await wait(1)                                            // stop latched, dog stands
        hub.setStick(left: true, CGPoint(x: 0, y: 1)); try await wait(1)         // must send nothing: stop on
        hub.setStick(left: true, nil)
        hub.clearEstop(); try await wait(1)                                      // clears stop
        hub.beginKillHold(); try await wait(0.4); hub.endKillHold()              // early release: no estop
        try await wait(1)
        hub.beginKillHold(); try await wait(HubClient.killHoldSeconds + 0.3); hub.endKillHold() // estop sent at 1.0 s
        hub.setStick(left: true, CGPoint(x: 0, y: 1)); try await wait(1)         // must send nothing: e-stop on
        hub.setStick(left: true, nil)
        hub.clearEstop(); try await wait(1)
    }

    /// DimOS goal round trip, the same calls the long-press and Cancel goal button make.
    @MainActor private static func nav(_ hub: HubClient, _ wait: (Double) async throws -> Void) async throws {
        for _ in 0..<25 where !hub.dimosOn { try await wait(0.2) }
        guard hub.dimosOn else { return }
        let p = hub.state.pose
        func ahead(_ fwd: Double, _ left: Double) -> (Double, Double) {
            (p.x + fwd * cos(p.yaw) - left * sin(p.yaw), p.y + fwd * sin(p.yaw) + left * cos(p.yaw))
        }
        var g = ahead(2.5, 0.8); hub.sendGoal(x: g.0, y: g.1); try await wait(4)  // planning -> driving, path drawn
        hub.cancelGoal(); try await wait(3)                                         // -> idle, path cleared
        g = ahead(40, 0); hub.sendGoal(x: g.0, y: g.1); try await wait(3)          // fake planner: failed, "no path"
        g = ahead(3.0, -1.0); hub.sendGoal(x: g.0, y: g.1)                     // left running for screenshots
    }

    /// Sport commands through the same calls the chips make. Ends with chips in done / rejected / greyed states.
    @MainActor private static func actions(_ hub: HubClient, _ wait: (Double) async throws -> Void) async throws {
        for _ in 0..<25 where hub.actions.items.isEmpty { try await wait(0.2) }
        hub.sendAction("stand"); try await wait(1.5)
        hub.sendAction("hello"); try await wait(1.5)                       // done, code 0
        hub.sendAction("wiggle_hips"); try await wait(1.5)                 // normal-table only: 3203, greyed out
        hub.sendAction("back_flip"); try await wait(1.5)                   // danger without confirm: refused
        hub.sendAction("speed_level", params: ["level": 1]); try await wait(1.5)
        hub.sendAction("classic_walk", params: ["on": true]); try await wait(1.5)  // toggle on
        hub.sendAction("handstand", params: ["on": true], confirm: true); try await wait(1.5)
        hub.sendAction("handstand", params: ["on": false]); try await wait(1.5)
        hub.sendAction("sit_down"); try await wait(1.5)
        hub.sendAction("dance2")                                            // replay forced 3205 (GO2HUB_REPLAY_REJECT)
    }
}
