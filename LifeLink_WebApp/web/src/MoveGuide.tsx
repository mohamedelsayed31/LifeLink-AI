import { useEffect, useState } from "react";

const arrows: Record<string, string> = { NEXT: "→", PREVIOUS: "←", CONFIRM: "↑", BACK: "↓" };
const names: Record<string, string> = { NEXT: "Next", PREVIOUS: "Previous", CONFIRM: "Confirm", BACK: "Back", EMERGENCY_SHORTCUT: "Emergency", CALL_NURSE_SHORTCUT: "Call nurse" };
const defaultMoves: Record<string, string> = { NEXT: "NEXT", PREVIOUS: "PREVIOUS", CONFIRM: "CONFIRM", BACK: "BACK" };

const arabic: Record<string, string> = {
  "Next": "التالي", "Previous": "السابق", "Confirm": "تأكيد", "Back": "رجوع", "Emergency": "طوارئ", "Call nurse": "استدعاء الممرضة",
  "Camera": "الكاميرا", "Camera is starting…": "الكاميرا تعمل الآن…", "Camera is not ready yet": "الكاميرا ليست جاهزة بعد", "Please wait…": "انتظر من فضلك…",
  "Ready: move now": "جاهز: تحرك الآن", "Reading your move…": "جارٍ قراءة الحركة…", "Hold still": "اثبت", "Wait…": "انتظر…", "Go back to the start": "ارجع إلى نقطة البداية",
  "Keep holding: ": "استمر في الثبات: ",
  "Hand": "اليد", "Object": "جسم", "hold 3 seconds": "اثبت 3 ثوانٍ",
  "Hold a sign for 1 second, or move your open hand:": "اثبت على الإشارة لمدة ثانية، أو حرّك يدك المفتوحة:", "Move the object, then stop for 1 second": "حرّك الجسم ثم توقف لمدة ثانية",
  "Move, then stop for 1 second": "تحرك ثم توقف لمدة ثانية", "Not recognised. ": "لم يتم التعرف على الحركة. ",
  "Stay inside the picture and stop at the end.": "ابقَ داخل الصورة وتوقف في النهاية.", "Make a bigger move.": "قم بحركة أكبر.", "Move, then stop for 1 second.": "تحرك ثم توقف لمدة ثانية.",
};

// The hand signs. "needs" = the patient setting that turns the sign on.
const signs = [
  { icon: "👉", action: "NEXT", needs: "index" }, { icon: "👈", action: "PREVIOUS", needs: "index" },
  { icon: "👍", action: "CONFIRM", needs: "thumb" }, { icon: "✊", action: "BACK", needs: "fist" },
  { icon: "☝️", action: "EMERGENCY_SHORTCUT", needs: "index" },
];

function lastResult(tr: (text: string) => string, ready: boolean, command = "", reason = "") {
  if (!ready) return tr("Camera is not ready yet");
  if (command === "REJECTED") return tr("Not recognised. ") + tr(
    reason.includes("lost") ? "Stay inside the picture and stop at the end." :
    reason.includes("small motion") ? "Make a bigger move." : "Move, then stop for 1 second.");
  return names[command] ? `✓ ${tr(names[command])}` : "";
}

// Simple words for the state of the camera program.
const states: Record<string, string> = { READY: "Ready: move now", CAPTURING: "Reading your move…", "HOLD STILL TO ARM": "Hold still", COOLDOWN: "Wait…", "RETURN TO START": "Go back to the start" };

/** Always-visible bar: the camera picture, the four moves and the result of the last one. */
export default function MoveGuide({ profileId, ready, command, reason, lang = "en", mood }: { mood?: string; profileId?: string; lang?: "en" | "ar"; ready: boolean; command?: string; reason?: string }) {
  const tr = (text: string) => lang === "ar" ? arabic[text] ?? text : text;
  const [moves, setMoves] = useState(defaultMoves);
  // Undefined = demo profile: every sign and object is on.
  const [setup, setSetup] = useState<{ signs?: string[]; channels?: string[] }>({});
  const [camera, setCamera] = useState<{ jpeg: string | null; state?: string | null; using?: string | null }>({ jpeg: null });
  // "HOLD NEXT" = the camera sees the sign for Next and waits until it was held long enough.
  const held = camera.state?.startsWith("HOLD ") ? camera.state.slice(5) : "";
  const sign = names[held];
  const objectOn = setup.channels?.includes("Object") ?? true;
  const object = objectOn && camera.using === "object";
  const handSigns = signs.filter(s => (setup.signs?.includes(s.needs) ?? true) && (s.action !== "EMERGENCY_SHORTCUT" || profileId));
  // Ask for the newest camera picture about 10 times a second.
  useEffect(() => {
    if (!ready) { setCamera({ jpeg: null }); return; }
    let timer: ReturnType<typeof setTimeout>, stopped = false;
    const next = async () => {
      try { const frame = await (await fetch("http://127.0.0.1:8000/api/vision/frame", { cache: "no-store" })).json(); if (!stopped) setCamera(frame); }
      catch { /* keep the last picture and try again */ }
      if (!stopped) timer = setTimeout(next, 50);
    };
    void next();
    return () => { stopped = true; clearTimeout(timer); };
  }, [ready]);
  // A calibrated patient may have a personal mapping (for example, right = Confirm).
  useEffect(() => {
    if (!profileId) { setMoves(defaultMoves); setSetup({}); return; }
    fetch(`http://127.0.0.1:8000/api/patient-controls/${encodeURIComponent(profileId)}/active`)
      .then(r => r.json()).then(d => { setMoves(d.mapping ?? defaultMoves); setSetup({ signs: d.signs, channels: d.channels }); }).catch(() => { setMoves(defaultMoves); setSetup({}); });
  }, [profileId]);
  return <div dir={lang === "ar" ? "rtl" : "ltr"} className={`move-guide ${ready && command === "REJECTED" ? "is-rejected" : ""}`}>
    <div className="move-guide-camera">{camera.jpeg ? <img src={`data:image/jpeg;base64,${camera.jpeg}`} alt="Your camera"/> : <span>{tr("Camera")}</span>}</div>
    <div className="move-guide-text">
    <b className={`move-guide-state ${ready && camera.state === "READY" ? "is-ready" : ""}`}>{sign ? `${tr("Keep holding: ")}${tr(sign)}` : tr(ready ? states[camera.state ?? ""] ?? "Please wait…" : "Camera is starting…")} <strong role="status">{lastResult(tr, ready, command, reason)}</strong>{mood && <span className="move-guide-mood">{mood}</span>}</b>
    <div className="move-guide-tips">
      <div className="move-guide-tabs"><span className={object ? "" : "is-on"}>✋ {tr("Hand")}</span>{objectOn && <span className={object ? "is-on" : ""}>🧴 {tr("Object")}</span>}</div>
      {object
        ? Object.entries(moves).map(([move, action]) => <div key={move} className="move-guide-tip"><i>🧴<b>{arrows[move]}</b></i>{tr(names[action])}</div>)
        : handSigns.map(s => <div key={s.action} className={`move-guide-tip ${s.action === held ? "is-held" : ""} ${s.action === "EMERGENCY_SHORTCUT" ? "is-emergency" : ""}`}><i>{s.icon}</i>{tr(names[s.action])}{s.action === "EMERGENCY_SHORTCUT" && <small>{tr("hold 3 seconds")}</small>}</div>)}
    </div>
    <span className="move-guide-moves">{object ? tr("Move the object, then stop for 1 second") : <>{tr("Hold a sign for 1 second, or move your open hand:")} {Object.entries(moves).map(([move, action]) => <span key={move}><b>{arrows[move]}</b> {tr(names[action])}</span>)}</>}</span>
    </div>
  </div>;
}
