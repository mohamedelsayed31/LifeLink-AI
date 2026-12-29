import { useEffect, useRef, useState } from "react";
import AirCursor, { type AirPointer } from "./AirCursor";
import MoveGuide from "./MoveGuide";

type Station = "welcome" | "patient" | "nurse";
type Status = { state: string; mode?: string; role?: string; room?: string; profile?: string; patient_id?: string; revision?: string; error?: string; process_running?: boolean; telemetry_stale?: boolean; telemetry?: { engine_state?: string; input_owner?: "air" | "classic"; tracking?: string[]; command?: string; channel?: string; distance?: number | null; reason?: string; accepted?: number; auto_rearms?: number; fps?: number; hands_seen?: number; pointer?: AirPointer } };
const api = "http://127.0.0.1:8000/api/vision";
// Serialise route changes, including React StrictMode's repeated mount.
let operation: Promise<unknown> = Promise.resolve();
function queueRequest(path: string, body?: object) {
  const request = operation.catch(() => {}).then(async () => {
    const response = await fetch(`${api}/${path}`, { method: "POST", ...(body ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Camera request failed");
    return data as Status;
  });
  operation = request.catch(() => {});
  return request;
}
export const pauseVision = () => queueRequest("stop");
export default function VisionPanel({ role, room, profileId, management = false, suspended = false, lang = "en", mood }: { mood?: string; role: Station; lang?: "en" | "ar"; room: string; profileId?: string; management?: boolean; suspended?: boolean }) {
  const [status, setStatus] = useState<Status>({state: "STARTING"});
  const [enabled, setEnabled] = useState(true);
  const [attempt, setAttempt] = useState(0);
  const [airRequested, setAirRequested] = useState(true);
  const [universalRequested, setUniversalRequested] = useState(true);
  const universalMode = role === "welcome" && universalRequested;
  const airMode = role === "nurse" && (management || airRequested);
  const pointerMode = airMode || universalMode;
  const cameraMode = universalMode ? "universal" : airMode ? "air_cursor" : "auto";
  useEffect(() => { if (role !== "welcome") setUniversalRequested(true); }, [role]);
  useEffect(() => { if (role !== "nurse") setAirRequested(true); }, [role]);
  const generation = useRef(0);
  useEffect(() => {
    const id = ++generation.current;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (suspended) {
      // The calibration wizard owns the camera. Do not issue start OR stop
      // requests from the panel until capture completion/cancellation.
      setStatus({state: "CALIBRATION"});
      return () => { disposed = true; };
    }
    setStatus({state: enabled ? "STARTING" : "STOPPING"});
    const current = () => !disposed && id === generation.current;
    const poll = async () => {
      if (!current()) return;
      try {
        const response = await fetch(`${api}/status`, {cache: "no-store"});
        if (!response.ok) throw new Error("Camera status unavailable");
        const value: Status = await response.json();
        if (current()) setStatus(value);
      } catch { if (current()) setStatus({state: "OFFLINE", error: "Camera service unavailable"}); }
      finally { if (current()) timer = setTimeout(poll, pointerMode ? 55 : 750); }
    };
    queueRequest(enabled ? "start" : "stop", enabled ? {role, room, profile_id: role === "patient" ? profileId : undefined, mode: cameraMode} : undefined).then(value => {
      if (current()) {setStatus(value); void poll();}
    }).catch(err => { if (current()) setStatus({state: "ERROR", error: String(err.message || err)}); });
    return () => { disposed = true; if (timer) clearTimeout(timer); };
  }, [role, room, profileId, enabled, attempt, cameraMode, pointerMode, suspended]);
  // Touchless: if the camera stops, start it again (3 tries) without a mouse click.
  const restarts = useRef(0);
  useEffect(() => {
    if (status.state === "RUNNING") restarts.current = 0;
    if (status.state !== "ERROR" || !enabled || suspended || restarts.current >= 3) return;
    const timer = setTimeout(() => { restarts.current++; setAttempt(n => n + 1); }, 3000);
    return () => clearTimeout(timer);
  }, [status.state, enabled, suspended]);
  // Technical details stay in the log; the user sees one simple sentence.
  useEffect(() => { if (status.error) console.warn("Camera:", status.error); }, [status.error]);
  const ar = lang === "ar";
  const expectedRoom = role === "welcome" ? "0" : role === "nurse" ? "station" : room;
  const matching = status.role === role && status.room === expectedRoom && (!enabled || status.mode === cameraMode) && (role !== "patient" || !profileId || status.patient_id === profileId);
  const t = matching && status.process_running && !status.telemetry_stale ? status.telemetry : undefined;
  if (suspended) return <aside className="vision-panel" aria-label="Calibration camera"><div className="vision-panel-heading"><strong>Calibration camera</strong><span className="vision-state">Recording</span></div><small>Air cursor paused until the sample recording ends.</small></aside>;
  return <><aside className="vision-panel" aria-label={universalMode ? "Universal welcome controls" : airMode ? "Touchless air cursor" : "Automatic gesture tracking"}>
    <div className="vision-panel-heading"><strong>{universalMode ? "Universal control · Air cursor / gestures" : airMode ? "Air cursor · Touchless control" : ar ? "تحكم باليد أو الذراع أو جسم" : "Control with hand, arm or object"}</strong><span className="vision-state">{!matching && enabled && status.process_running ? "Switching camera mode" : ({RUNNING: ar ? "تعمل" : "Camera on", STARTING: ar ? "تبدأ" : "Camera starting", STOPPING: "Camera off", STOPPED: ar ? "متوقفة" : "Camera off", ERROR: ar ? "لا تعمل" : "Camera problem", OFFLINE: ar ? "لا تعمل" : "Camera problem"} as Record<string, string>)[status.state] ?? status.state}</span></div>
    {pointerMode ? <>
      <div className="vision-panel-info">{universalMode && <span><strong>{t?.input_owner === "air" ? "Air cursor active" : t?.input_owner === "classic" ? "Classic gestures ready" : "Waiting for camera"}</strong></span>}<span>{t?.pointer?.gesture === "scroll" ? (t.pointer.scroll_direction === "up" ? "Scrolling up ↑" : t.pointer.scroll_direction === "down" ? "Scrolling down ↓" : t.pointer.scroll_ready ? "Scroll ready · neutral" : "Hold two fingers to start") : t?.pointer?.visible ? "Index finger tracked" : t?.hands_seen === 0 ? "Hand not detected" : t?.pointer?.hand_tracked ? "Hand locked · adjusting pose" : t?.pointer?.holding ? "Reacquiring fingertip" : status.telemetry_stale ? "Waiting for camera frames" : "Raise one or two fingers"}</span></div>
      <small>{universalMode ? "Point with one finger for 1 second to select, then select Continue. Two fingers: hold, raise or lower to scroll continuously. Open hand, arm or object: navigate; thumbs up: confirm; fist: back. Lower your hand briefly when changing methods." : "One finger: point and hold for 1 second to select. Two fingers: hold briefly, then raise or lower and hold for continuous scrolling. Return to the starting height or lower your hand to stop."}</small>
      {enabled && <AirCursor key={role + ":" + cameraMode} scope={universalMode ? "welcome" : "nurse"} active={!!(matching && status.process_running)} pointer={t?.pointer} requireRelease={management || role === "nurse"} exitLabel={management ? "Pause air cursor" : universalMode ? "Classic only" : "Classic gestures"} onExit={() => management ? setEnabled(false) : universalMode ? setUniversalRequested(false) : setAirRequested(false)}/>} 
    </> : null}
    {status.error && <p role="status">{ar ? "الكاميرا لا تعمل. تتم المحاولة مرة أخرى. إذا استمرت المشكلة اطلب الممرضة." : role === "patient" ? "The camera is not working. Trying again. If it does not start, please ask the nurse." : "The camera is not working. Trying again. Check the camera cable, then choose Reconnect."}</p>}
    <div className="vision-panel-actions"><button type="button" onClick={() => setEnabled(v => !v)}>{enabled ? (ar ? "إيقاف الكاميرا" : "Pause camera") : (ar ? "تشغيل الكاميرا" : "Resume camera")}</button>{enabled && <button type="button" onClick={() => setAttempt(n=>n+1)}>{ar ? "إعادة الاتصال" : "Reconnect"}</button>}
      {role === "nurse" && !management && <button type="button" aria-pressed={airMode} onClick={() => {setAirRequested(v => !v); setEnabled(true);}}>{airMode ? "Classic gestures" : "Air cursor"}</button>}
      {role === "welcome" && <button type="button" aria-pressed={universalMode} onClick={() => {setUniversalRequested(v => !v); setEnabled(true);}}>{universalMode ? "Classic gestures only" : "Universal control"}</button>}
      </div>
  </aside>
  {!pointerMode && enabled && <MoveGuide profileId={profileId} ready={!!t} command={t?.command} reason={t?.reason} lang={lang} mood={mood}/>}</>;
}
