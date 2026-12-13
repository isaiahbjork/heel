// Decode checks for the external-camera models (Sources/CameraModels.swift), contract v1. Mac only, no Simulator.
import Foundation

var failed = 0
func check(_ ok: Bool, _ what: String) {
    print(ok ? "ok   \(what)" : "FAIL \(what)")
    if !ok { failed += 1 }
}
func decode<T: Decodable>(_ t: T.Type, _ s: String) -> T? { try? JSONDecoder().decode(t, from: Data(s.utf8)) }

struct StateCams: Decodable {
    var cameras: [ExternalCamera] = []
    enum K: String, CodingKey { case cameras }
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        cameras = (try? c.decodeIfPresent(LossyList<ExternalCamera>.self, forKey: .cameras))?.items ?? []
    }
}

// Full camera, as GET /cameras / state.cameras sends it (mock_hub output, 2026-12-12).
let full = #"{"cameras":[{"id":"side-yard-mock","name":"Side yard (mock)","kind":"usb","live":true,"fps":10.0,"w":1280,"h":720,"calibrated":false,"last_event":{"camera":"side-yard-mock","id":"ev3","ts":1797102494.7,"label":"ball","description":"x","box":[0.58,0.77,0.09,0.16],"ground":{"x":4.38,"y":-2.16,"frame":"M"},"snapshot":"/cameras/side-yard-mock/events/ev3.jpg"}}]}"#
let s1 = decode(StateCams.self, full)
check(s1?.cameras.count == 1, "full camera decodes")
let c = s1?.cameras.first
check(c?.live == true && c?.w == 1280 && c?.fps == 10, "live, w, fps")
check(c?.title == "Side yard (mock) camera", "title adds 'camera'")
check(c?.lastEvent?.label == "ball" && c?.lastEvent?.box?.count == 4, "last_event decodes")

// Missing cameras key, null, [] and a bad element next to a good one.
check(decode(StateCams.self, #"{}"#)?.cameras.isEmpty == true, "missing cameras -> []")
check(decode(StateCams.self, #"{"cameras":null}"#)?.cameras.isEmpty == true, "null cameras -> []")
let mixed = decode(StateCams.self, #"{"cameras":[{"name":"no id"},{"id":7,"live":"yes","fps":"x"},{"id":"cam2","name":"Side yard camera","live":false}]}"#)
check(mixed?.cameras.map(\.id) == ["7", "cam2"], "bad element skipped, int id kept")
check(mixed?.cameras.first?.live == false && mixed?.cameras.first?.name == "7", "odd fields fall back")
check(mixed?.cameras.last?.title == "Side yard camera", "no double 'camera'")

// camera_event over the WS.
let ev = decode(CameraEvent.self, #"{"t":"camera_event","camera":"side-yard-mock","id":"ev1","ts":1797102494,"label":"person","description":"walks past","box":[0.1,0.2,0.3,0.4],"ground":{"x":1,"y":2.5,"frame":"M"},"snapshot":"/cameras/side-yard-mock/events/ev1.jpg"}"#)
check(ev?.id == "ev1" && ev?.ts == 1797102494 && ev?.box == [0.1, 0.2, 0.3, 0.4], "camera_event decodes")
check(ev?.ground == CameraEvent.Ground(x: 1, y: 2.5, frame: "M"), "ground point")
let ev2 = decode(CameraEvent.self, #"{"t":"camera_event","camera":"c","id":12,"label":"car","box":[0.1,0.2],"ground":null}"#)
check(ev2?.id == "12" && ev2?.box == nil && ev2?.ground == nil && ev2?.snapshot == nil, "short box / null ground tolerated")
check(decode(CameraEvent.self, #"{"t":"camera_event","camera":"c"}"#) == nil, "event without id rejected")

// Paths.
check(CameraPaths.video("side-yard") == "/cameras/side-yard/video.mjpeg", "video path: full size, every frame")
check(CameraPaths.video("side-yard", pip: true) == "/cameras/side-yard/video.mjpeg?max_w=640&fps=10", "pip path")
check(CameraPaths.video("a/b c") == "/cameras/a%2Fb%20c/video.mjpeg", "id escaped as one segment")
check(CameraPaths.snapshot("side-yard") == "/cameras/side-yard/snapshot.jpg", "snapshot path")

print(failed == 0 ? "ALL OK" : "\(failed) FAILED")
exit(failed == 0 ? 0 : 1)
