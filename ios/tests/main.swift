// Contract v1 decode checks for Sources/Agent/AgentModels.swift (Mac, no Simulator): run tests/agent_models_test.sh
import Foundation

var fails = 0
func check(_ ok: Bool, _ what: String) { print(ok ? "PASS" : "FAIL", what); if !ok { fails += 1 } }
func j(_ s: String) -> Data { s.data(using: .utf8)! }

// state.agent / state.memory inside a full state message
let st = try! JSONDecoder().decode(AgentMemoryStateFields.self, from: j("""
{"t":"state","pose":{"x":1,"y":2,"yaw":0},"agent":{"status":"working","task":"find the orange ball","step":3,"calls":5,
 "viewpoints":[{"x":1.5,"y":-2,"yaw":0.3,"n":1},{"x":4,"y":1,"n":2}]},
 "memory":{"frames":812,"places":2,"coverage_pct":37.5}}
"""))
check(st.agent?.status == "working" && st.agent?.step == "3" && st.agent?.calls == 5, "state.agent status/step/calls")
check(st.agent?.viewpoints?.count == 2 && st.agent?.viewpoints?[1].n == 2, "state.agent viewpoints")
check(st.memory?.frames == 812 && st.memory?.places == 2 && st.memory?.coveragePct == 37.5, "state.memory")
let old = try! JSONDecoder().decode(AgentMemoryStateFields.self, from: j(#"{"t":"state","pose":{}}"#))
check(old.agent == nil && old.memory == nil, "older hub: no agent/memory")
let nk = try! JSONDecoder().decode(AgentMemoryStateFields.self, from: j(#"{"agent":{"status":"no_key","task":null,"step":null}}"#))
check(nk.agent?.status == "no_key" && nk.agent?.step == nil, "no_key with nulls")

// agent_event kinds
let ev = try! JSONDecoder().decode(AgentEvent.self, from: j("""
{"t":"agent_event","id":"a1","kind":"found","text":"Orange ball by the fence","found":{"x":6.2,"y":-1.1,"frame":4711}}
"""))
check(ev.kind == .found && ev.task == "a1" && ev.found?.p.x == 6.2 && ev.found?.frame?.raw == "4711" && ev.frame?.raw == "4711", "agent_event found (int frame)")
let ev2 = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","id":"a1","kind":"viewpoints","viewpoints":[{"x":1,"y":2,"yaw":0,"n":1},{"bad":1}]}"#))
check(ev2.kind == .viewpoints && ev2.viewpoints == nil, "viewpoints with a bad row -> nil (whole list strict)")
let ev3 = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","id":"a1","kind":"tool","text":"go_to(3.0, 1.0)","frame":"f_0012"}"#))
check(ev3.kind == .tool && ev3.frame?.raw == "f_0012" && ev3.frame?.path == "/memory/frame/f_0012.jpg" || ev3.frame?.path == "/memory/frame/f%5F0012.jpg", "tool event + string frame id")
let ev4 = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","id":"a2","kind":"newkind"}"#))
check(ev4.kind == .other && ev4.kindRaw == "newkind", "unknown kind kept")
check(AgentEvent.Kind.cancelled.terminal && !AgentEvent.Kind.say.terminal, "terminal kinds")

// memory_result
let mr = try! JSONDecoder().decode(MemoryResult.self, from: j("""
{"t":"memory_result","id":"q1","hits":[{"frame":12,"x":1,"y":2,"yaw":0.1,"score":0.31,"t":1765480000.5},{"frame":13},{"frame":"14","x":3,"y":4}]}
"""))
check(mr.id == "q1" && mr.hits.count == 2 && mr.hits[0].score == 0.31 && mr.hits[1].frame.raw == "14", "memory_result (bad row skipped)")

// places
let pl = Place.parseList(j(#"[{"name":"front door","x":2.5,"y":-1,"yaw":1.57,"frame":99},{"name":"x"}]"#))
check(pl?.count == 1 && pl?[0].name == "front door" && pl?[0].photo?.raw == "99", "GET /memory/places list")
let pl2 = Place.parseList(j(#"{"places":[{"name":"gate","x":0,"y":0,"thumb":"t1"}]}"#))
check(pl2?.first?.photo?.raw == "t1", "places wrapped + thumb")

// coverage: 3x2 grid, cell (0,0) and (2,1) seen
let cells = Data([1, 0, 0, 0, 0, 1]).base64EncodedString()
let cov = Coverage.parse(j(#"{"res":0.1,"origin":[-1.0,2.0],"w":3,"h":2,"b64":"\#(cells)"}"#))
check(cov?.w == 3 && cov?.h == 2 && cov?.seenCount == 2 && cov?.inOdomFrame == false, "coverage parse")
if let c = cov {
    let px = c.rgba(seen: (9, 9, 9, 40))
    // image row 0 = grid row 1 (highest y): seen at x=2 -> pixel 2; image row 1 = grid row 0: seen at x=0 -> pixel 3
    check(px[2 * 4 + 3] == 40 && px[3 * 4 + 3] == 40 && px[0 * 4 + 3] == 0, "coverage rgba flipped north-up")
}
check(Coverage.parse(j(#"{"res":0.1,"origin":[0,0],"w":3,"h":2,"b64":"AA=="}"#)) == nil, "short coverage rejected")

// go2agent as built: step = tool name; tool / thumb / x / y on events; a live "user" from the hub is its echo of an agent_task
let st2 = try! JSONDecoder().decode(AgentMemoryStateFields.self, from: j(#"{"agent":{"status":"working","step":"map_image","calls":2}}"#))
check(st2.agent?.step == "map_image", "state.agent.step tool name")
let te = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","id":"a1","kind":"tool","text":"memory_search(text='ball')","tool":"memory_search"}"#))
check(te.kind == .tool && te.tool == "memory_search", "tool event name")
let se = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","id":"a1","kind":"seen","x":1.5,"y":-2,"frame":12,"thumb":"AAAA"}"#))
check(se.x == 1.5 && se.y == -2 && se.frame?.raw == "12" && se.thumb == "AAAA", "seen event x/y/frame/thumb")
let ue = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","kind":"user","text":"x"}"#))
check(ue.kind == .user && ue.hubEcho && ue.delivery == nil, "hub user kind = echo of an agent_task")

// go2ground: frames = the exact images Claude got (ints or strings), absent = []
let fe = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","id":"a1","kind":"tool","tool":"look_around","frames":[101,"102",null,{"x":1},103.0]}"#))
check(fe.frames.map(\.raw) == ["101", "102", "103"], "tool event frames list (bad entries skipped)")
check(te.frames.isEmpty, "no frames field = empty")

// chats (go2chats): chat id on events + state, agent_chats list, agent_chat history, phone archive round trip
let ce = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","id":"a1","chat":"c-1","kind":"say","text":"hi"}"#))
check(ce.chat == "c-1", "agent_event chat id")
let tse = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","kind":"say","ts":1765480000.25}"#))
check(abs(tse.at.timeIntervalSince1970 - 1765480000.25) < 0.01, "hub ts -> event time")
let sc = try! JSONDecoder().decode(AgentMemoryStateFields.self, from: j(#"{"agent":{"status":"working","task":"x","chat":"c-9"}}"#))
check(sc.agent?.chat == "c-9", "state.agent.chat")
let cl = ChatSummary.parseList(j(#"{"t":"agent_chats","chats":[{"chat":"c1","title":"find the ball","updated":1765480000.5,"n":3},{"title":"no id"},{"chat":"c2","updated":1765480000500}]}"#))
check(cl?.count == 2 && cl?[0].title == "find the ball" && cl?[0].n == 3 && abs((cl?[1].updated.timeIntervalSince1970 ?? 0) - 1765480000.5) < 0.01, "agent_chats list (ms + bad row)")
check(ChatSummary.parseList(j(#"{"t":"agent_chats","chats":[]}"#))?.isEmpty == true, "agent_chats empty")
let hist = ChatHistory.parse(j(#"{"t":"agent_chat","chat":"c1","events":[{"kind":"user","text":"find the ball","chat":"c1"},{"kind":"say","text":"Looking","id":"a1"},7,{"kind":"done","text":"Found it"}]}"#))
check(hist?.chat == "c1" && hist?.events.count == 3 && hist?.events[0].kind == .user && hist?.events[2].kind == .done, "agent_chat history keeps user turns")
var u = AgentEvent(kind: .user, text: "go to the door"); u.chat = "c3"; u.task = "a9"
var f = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"id":"a9","chat":"c3","kind":"found","text":"door","found":{"x":1,"y":2,"frame":5,"pose_frame":"M"},"frames":[5,6],"viewpoints":[{"x":1,"y":2,"n":1}]}"#))
f.seq = 4
let enc = try! JSONEncoder().encode([u, f])
let back = try! JSONDecoder().decode([AgentEvent].self, from: enc)
check(back[0].kind == .user && back[0].text == "go to the door" && back[0].chat == "c3" && back[0].task == "a9", "archive round trip: user row")
check(back[1].kind == .found && back[1].found?.p.inMapFrame == true && back[1].frame?.raw == "5" && back[1].frames.map(\.raw) == ["5", "6"] && back[1].viewpoints?.first?.n == 1, "archive round trip: found + frames + viewpoints")
check(abs(back[0].at.timeIntervalSince(u.at)) < 0.01, "archive round trip: time")
check(ChatSummary.title(from: "find the orange ball, it's in the backyard near the fence please") == "find the orange ball, it's in the…", "title from first words")

let echo = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"t":"agent_event","kind":"user","id":"a1","msg":"a7","chat":"c1","text":"also check the fence","queued":true}"#))
check(echo.kind == .user && echo.task == "a1" && echo.msg == "a7", "mid-task echo: id = running task, msg = sent id")
let fh = try! JSONDecoder().decode(AgentEvent.self, from: j(#"{"kind":"found","found":{"x":1,"y":2,"here":true,"dist_m":0.8}}"#))
check(fh.found?.here == true && fh.found?.distM == 0.8, "found here + dist_m")
print(fails == 0 ? "ALL PASS" : "\(fails) FAIL")
exit(fails == 0 ? 0 : 1)
