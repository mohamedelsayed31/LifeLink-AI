import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { categories, title, type Category, type Lang, type Option } from "./data/catalog";
import { openLifeLink, type Command, type LifeLinkRequest, type ServerMessage } from "./api/socket";
import VisionPanel from "./VisionPanel";
import FacePanel, { gazeOptions } from "./FacePanel";
import type { Point } from "./face/gazeMap";
import WelcomeScreen from "./WelcomeScreen";
import PatientControls from "./PatientControls";
import { profileGreeting, resolveManualProfile, savedProfileId, saveProfileId, type Profile } from "./api/profiles";
import "./profile-theme.css";
import { Icon, CategoryIcon } from "./ui/Icons";
import HospitalMap from "./HospitalMap";
import EmergencyAlerts from "./EmergencyAlerts";
import { useLifeLinkVoice } from "./VoiceAssistant";
import { useScrollToSelected } from "./useScrollToSelected";

type Role = "home" | "patient" | "nurse";
type Connection = ReturnType<typeof openLifeLink>;
const currentRole = (): Role => location.hash === "#/patient" ? "patient" : location.hash === "#/nurse" ? "nurse" : "home";
const timeInCairo = (value: string) => value ? new Date(value).toLocaleTimeString("en-EG", { hour: "2-digit", minute: "2-digit", timeZone: "Africa/Cairo" }) : "—";
const priorityRank: Record<string, number> = { URGENT: 0, HIGH: 1, NORMAL: 2 };
const statusText: Record<string, string> = { SENT: "Sent", RECEIVED: "Received", ACKNOWLEDGED: "Acknowledged", RESOLVED: "Resolved" };
const statusArabic: Record<string, string> = { SENT: "تم الإرسال", RECEIVED: "وصل", ACKNOWLEDGED: "تم القبول", RESOLVED: "تم" };
const waitingMinutes = (request: LifeLinkRequest) => Math.max(0, Math.floor((Date.now() - Date.parse(request.created_at)) / 60000));
const sortRequests = (requests: LifeLinkRequest[]) => [...requests].sort((a, b) =>
  (priorityRank[a.priority] ?? 3) - (priorityRank[b.priority] ?? 3) || Date.parse(a.created_at) - Date.parse(b.created_at));
const upsert = (requests: LifeLinkRequest[], next: LifeLinkRequest) =>
  requests.some(r => r.id === next.id) ? requests.map(r => r.id === next.id ? next : r) : [next, ...requests];

function Brand() {
  return <div className="ll-brand"><span className="ll-mark"><Icon name="heart" size={29} /></span><span>LifeLink <b>AAC</b></span></div>;
}
function LinkRole({ to, children }: { to: "home" | "patient" | "nurse"; children: React.ReactNode }) {
  return <a className="role-link" href={to === "home" ? "#/" : `#/${to}`}>{children}</a>;
}
function ConnectionPill({ online, lang = "en" }: { online: boolean; lang?: Lang }) {
  return <span className={`connection ${online ? "online" : "offline"}`}><span className="connection-dot" />{lang === "ar" ? (online ? "متصل" : "غير متصل") : online ? "Live" : "Offline"}</span>;
}
function Pill({ children, tone = "neutral" }: { children: React.ReactNode; tone?: string }) {
  return <span className={`pill ${tone.toLowerCase()}`}>{children}</span>;
}

function Home() {
  return <div className="home-shell">
    <header className="site-header"><Brand /></header>
    <div className="home-hero">
      <div><span className="eyebrow">CONNECTED PATIENT CARE</span>
      <h1>Care starts with <em>communication.</em></h1>
      <p>Simple communication for patients. Clear, timely responses for nurses.</p></div>
      <div className="hero-signal"><div className="hero-orbit">✦</div><strong>Connected care</strong><span>Patient → Nurse → Patient</span></div>
    </div>
    <div className="portal-grid">
      <LinkRole to="patient"><article className="portal-card"><div className="portal-icon">🛏️</div><div><div className="eyebrow">Patient workspace</div><h2>Patient Portal</h2><p>Choose what you need and track your request.</p><span className="portal-action">Enter patient station →</span></div></article></LinkRole>
      <LinkRole to="nurse"><article className="portal-card nurse-card"><div className="portal-icon">🩺</div><div><div className="eyebrow">Nurse workspace</div><h2>Nurse Station</h2><p>See patient requests, respond and track care.</p><span className="portal-action">Enter nurse station →</span></div></article></LinkRole>
    </div>
    <div className="disclaimer">University demonstration only. Not a validated medical device or emergency-call replacement.</div>
  </div>;
}

/** Redraw every few seconds, so waiting times stay correct. */
function useClock() {
  const [, tick] = useState(0);
  useEffect(() => { const timer = setInterval(() => tick(n => n + 1), 10000); return () => clearInterval(timer); }, []);
}
/** Leaving a station needs Back twice, so one wrong move cannot do it. */
function useLeaveTwice() {
  const [asking, setAsking] = useState(false);
  useEffect(() => { if (!asking) return; const timer = setTimeout(() => setAsking(false), 10000); return () => clearTimeout(timer); }, [asking]);
  return { asking, back: () => { if (asking) window.location.hash = "#/"; else setAsking(true); }, stay: () => setAsking(false) };
}

function GestureBar({ onCommand, lang = "en" }: { onCommand: (command: Command) => void; lang?: Lang }) {
  const ar = lang === "ar";
  return <nav className="gesture-bar" aria-label="Touchless controls">
    <button type="button" onClick={() => onCommand("PREVIOUS")}><Icon name="arrow-left"/><span>{ar ? "السابق" : "Previous"}</span></button>
    <button type="button" onClick={() => onCommand("NEXT")}><Icon name="arrow-right"/><span>{ar ? "التالي" : "Next"}</span></button>
    <button type="button" className="gesture-confirm" onClick={() => onCommand("CONFIRM")}><Icon name="check"/><span>{ar ? "تأكيد" : "Confirm"}</span></button>
    <button type="button" onClick={() => onCommand("BACK")}><Icon name="back"/><span>{ar ? "رجوع" : "Back"}</span></button>
  </nav>;
}
const categoryLabel = (id: string) => categories.find(item => item.id === id)?.en || id.replaceAll("_", " ");

const voiceRequestDetails = (request: LifeLinkRequest, language: Lang) => {
  const category = categories.find(item => item.id === request.category);
  const option = category?.options.find(item => item.en === request.details || item.ar === request.details);
  return option ? title(option, language) : (request.details || title(category ?? {en: "Assistance", ar: "مساعدة"}, language));
};

// Touchless language switch: the last card, chosen with the same moves as the others.
const languageCard: Category = { id: "LANGUAGE", en: "العربية", ar: "English", emoji: "", priority: "NORMAL", options: [] };
// Eye tracking (gaze): started and stopped with the same moves. Its options are not requests, so nothing is sent.
const gazeCard: Category = { id: "GAZE", en: "Eye tracking", ar: "تتبع العين", emoji: "", priority: "NORMAL", options: gazeOptions };
const patientCards = [...categories, gazeCard, languageCard];

// The question after a painful face.
const offerText = { en: "You look uncomfortable. Do you want to call the nurse?", ar: "يبدو أنك غير مرتاح. هل تريد استدعاء الممرضة؟" };

type PatientPhase = "category" | "option" | "review" | "sent";
function PatientPortal({room, setRoom, profile, lang, setLang, setMood}: {setMood: (mood: string) => void; lang: Lang; setLang: (lang: Lang) => void; room: string; setRoom: (room: string) => void; profile: Profile}) {
  const [draftRoom, setDraftRoom] = useState(room);
  useClock();
  const leave = useLeaveTwice();
  const [phase, setPhase] = useState<PatientPhase>("category");
  const [index, setIndex] = useState(0);
  const [selectedCategory, setCategory] = useState<Category | null>(null);
  const [selectedOption, setOption] = useState<Option | null>(null);
  const [lastRequest, setLastRequest] = useState<LifeLinkRequest | null>(null);
  const [online, setOnline] = useState(false);
  const [error, setError] = useState("");
  const [emergencyArmed, setEmergencyArmed] = useState(false);
  const [emergencyShortcut, setEmergencyShortcut] = useState(false);
  const [pending, setPending] = useState(false);
  const [alreadySent, setAlreadySent] = useState(false);
  const conn = useRef<Connection | null>(null);
  const patientVoice = useLifeLinkVoice(lang);
  const pendingRef = useRef(pending);
  pendingRef.current = pending;
  const languageRef = useRef(lang);
  languageRef.current = lang;
  const voiceLastStatus = useRef<{id: string; status: string} | null>(null);
  const commandRef = useRef<(cmd: Command | "EMERGENCY_SHORTCUT" | "CALL_NURSE_SHORTCUT", inputMode?: "auto" | "demo") => void>(() => {});
  // --- Emotion and gaze ---
  const [gazeAction, setGazeAction] = useState({ id: "", n: 0 });
  const doGaze = (id: string) => setGazeAction(last => ({ id, n: last.n + 1 }));
  const [calibrating, setCalibrating] = useState(false);
  const [offer, setOffer] = useState(false);                    // help that is offered now, after a painful face
  const quietUntil = useRef(0);                                  // do not ask again too soon
  const [gazedIndex, setGazedIndex] = useState<number | null>(null);
  const [frequent, setFrequent] = useState<string[]>([]);        // the two cards the patient looks at most
  const gazeTime = useRef<Record<string, number>>({});
  const gazeDwell = useRef<{ index: number | null; since: number; seen: number; used: boolean; last: number }>({ index: null, since: 0, seen: 0, used: false, last: 0 });
  const lastMove = useRef(0);
  const now = useRef({ phase, offer }); now.current = { phase, offer };
  const selections = phase === "category" ? patientCards : phase === "option" ? selectedCategory?.options ?? [] : [];
  const stageTitle = phase === "category" ? (lang === "ar" ? "بماذا يمكننا مساعدتك؟" : "How can we help you?") :
    phase === "option" ? (selectedCategory ? title(selectedCategory, lang) : "Choose a request") :
    phase === "review" ? (lang === "ar" ? "راجع طلبك" : "Review your request") :
    (lang === "ar" ? "حالة الطلب" : "Request status");

  function execute(command: Command | "EMERGENCY_SHORTCUT" | "CALL_NURSE_SHORTCUT", inputMode: "auto" | "demo" = "demo") {
    if (pending) return;
    lastMove.current = performance.now();
    if (calibrating) { // while the patient follows the dots, only Back (cancel) and the two shortcuts work
      if (command === "BACK") doGaze("cancel");
      if (command !== "EMERGENCY_SHORTCUT" && command !== "CALL_NURSE_SHORTCUT") return;
      doGaze("cancel");
    }
    if (offer) {
      setOffer(false); quietUntil.current = Date.now() + 60000;
      if (command === "BACK") return; // Back = "I'm OK"
      if (command === "CONFIRM") { setCategory(categories.find(c => c.id === "NURSE")!); setPhase("option"); setIndex(0); return; }
    }
    if (command !== "BACK") leave.stay();
    if (command === "EMERGENCY_SHORTCUT" || command === "CALL_NURSE_SHORTCUT") {
      const urgent = command === "EMERGENCY_SHORTCUT";
      if (phase === "review" && selectedCategory?.id === "EMERGENCY") return;
      if (!urgent && phase === "review" && selectedCategory?.id === "NURSE") return;
      const category = categories.find(c => c.id === (urgent ? "EMERGENCY" : "NURSE"));
      const option = category?.options.find(o => o.id === (urgent ? "urgent_assistance" : "need_nurse_now"));
      if (!category || !option) return;
      setCategory(category); setOption(option); setIndex(0); setEmergencyArmed(false);
      setEmergencyShortcut(true); setError(""); setPhase("review");
      return; // Neither shortcut submits or counts as a confirmation.
    }
    if (command === "NEXT" || command === "PREVIOUS") {
      if (selections.length > 0) setIndex(i => (i + (command === "NEXT" ? (lang === "ar" ? -1 : 1) : (lang === "ar" ? 1 : -1)) + selections.length) % selections.length);
      return;
    }
    if (command === "BACK") {
      setError("");
      setEmergencyArmed(false);
      if (emergencyShortcut) { setEmergencyShortcut(false); setPhase("category"); setIndex(0); return; }
    
      if (phase === "option") {
        setPhase("category");
        setIndex(Math.max(0, patientCards.findIndex(c => c.id === selectedCategory?.id)));
      } else if (phase === "review") {
        setPhase("option");
        setIndex(Math.max(0, selectedCategory?.options.findIndex(o => o.id === selectedOption?.id) ?? 0));
      } else if (phase === "sent") {
        setPhase("category");
        setIndex(0);
      } else if (phase === "category") {
        leave.back();
      }
    
      return;
    }    
    if (command !== "CONFIRM") return;
    if (phase === "category" && patientCards[index] === languageCard) { setLang(lang === "en" ? "ar" : "en"); return; }
    if (phase === "category") { setEmergencyShortcut(false); setCategory(patientCards[index]); setPhase("option"); setIndex(0); }
    else if (phase === "option" && selectedCategory === gazeCard) { doGaze(gazeOptions[index].id); setPhase("category"); setIndex(0); }
    else if (phase === "option") { setOption(selectedCategory!.options[index]); setPhase("review"); setEmergencyArmed(false); }
    else if (phase === "review" && selectedCategory && selectedOption && !pending) {
      if (selectedCategory.id === "EMERGENCY" && !emergencyArmed) { setEmergencyArmed(true); return; }
      try {
        conn.current?.send({ type: "request_create", category: selectedCategory.id,
          details: title(selectedOption, lang), confirmations: selectedCategory.id === "EMERGENCY" ? 2 : 1,
          input_mode: inputMode });
        if (!conn.current) throw new Error("Bridge is offline. Nothing was sent.");
        setPending(true); setError("");
      } catch (e) { setError((e as Error).message); }
    }
    else if (phase === "sent") { setPhase("category"); setIndex(0); } // same as the New request button
  }
  commandRef.current = execute;

  // Gaze: looking at a card for about 1 second selects it. It never confirms or sends.
  const handleGaze = useCallback((point: Point | null) => {
    const d = gazeDwell.current, t = performance.now();
    const card = point ? document.elementFromPoint(point.x, point.y)?.closest<HTMLElement>("[data-gaze-index]") : null;
    const i = card ? Number(card.dataset.gazeIndex) : null;
    if (i === d.index) d.seen = t;
    // Eyes shake a little: leaving the card for a moment does not count.
    if (i !== d.index && t - d.seen > 350) { Object.assign(d, { index: i, since: t, seen: t, used: false }); setGazedIndex(i); }
    // The hand is stronger: the eyes wait 3 seconds after a move.
    else if (i !== null && i === d.index && !d.used && t - d.since >= 900 && t - lastMove.current > 3000 && !now.current.offer) { d.used = true; setIndex(i); }
    if (card && d.last && now.current.phase === "category") {
      const id = card.dataset.gazeId!, times = gazeTime.current;
      times[id] = (times[id] ?? 0) + Math.min(250, t - d.last);
      const top = Object.keys(times).filter(k => times[k] >= 3000).sort((a, b) => times[b] - times[a]).slice(0, 2);
      setFrequent(old => old.join() === top.join() ? old : top);
    }
    d.last = point ? t : 0;
  }, []);
  // Emotion: after a painful face, select the Nurse card and offer help. The patient still decides.
  const handleCare = useCallback((pain: boolean) => {
    if (!pain) { setOffer(false); return; }
    if (now.current.phase !== "category" || now.current.offer || Date.now() < quietUntil.current) return;
    now.current.offer = true; setOffer(true); setIndex(categories.findIndex(c => c.id === "NURSE"));
    patientVoice.speak(offerText[languageRef.current]);
  }, []);

  useEffect(() => {
    setOnline(false);
    setPending(false);
    const socket = openLifeLink("patient", room, lang, message => {
      if (message.type === "input_event" && message.room === room && message.source === "auto" && message.command) {
        commandRef.current(message.command, "auto");
      }
      if ((message.type === "request_created" || message.type === "request_duplicate") && message.request) {
        const request = message.request;
        voiceLastStatus.current = { id: request.id, status: request.status };
        setLastRequest(request); setPhase("sent"); setPending(false); setEmergencyShortcut(false);
        setAlreadySent(message.type === "request_duplicate");
        // Speak only after the server confirms creation, not during gesture review.
        if (message.type === "request_created") {
          patientVoice.speak(languageRef.current === "ar"
            ? `تم إرسال طلبك. ${voiceRequestDetails(request, "ar")}`
            : `Your request was sent. ${voiceRequestDetails(request, "en")}`);
        }
      }
      if (message.type === "status_updated" && message.request) {
        const request = message.request;
        const previous = voiceLastStatus.current;
        if (previous?.id === request.id && previous.status !== request.status) {
          if (request.status === "ACKNOWLEDGED") {
            patientVoice.speak(languageRef.current === "ar"
              ? "الممرضة استلمت طلبك." : "Your nurse has acknowledged your request.");
          } else if (request.status === "RESOLVED") {
            patientVoice.speak(languageRef.current === "ar"
              ? "تم تحديد الطلب كمكتمل. إذا كنت لا تزال تحتاج مساعدة، أرسل طلبًا جديدًا."
              : "Your request has been marked resolved. If you still need help, send a new request.");
          }
          voiceLastStatus.current = { id: request.id, status: request.status };
        }
        setLastRequest(current => current?.id === request.id ? request : current);
      }
      if (message.type === "error") { setError(message.message || "Server error"); setPending(false); }
    }, isOnline => {
      setOnline(isOnline);
      if (isOnline) setError(old => old === "Socket server is offline" ? "" : old); // connected again
      // Connection lost while sending: unlock the screen. Sending again is safe,
      // the server does not save the same open request twice.
      if (!isOnline && pendingRef.current) {
        setPending(false);
        setError(languageRef.current === "ar" ? "انقطع الاتصال. أكد مرة أخرى لإرسال الطلب." : "Connection lost. Confirm again to send your request.");
      }
    }, profile.id);
    conn.current = socket;
    return () => { conn.current = null; socket.close(); };
  }, [room, lang, profile.id]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.repeat) return;
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLButtonElement) return;
      const cmd = event.key === "ArrowRight" ? "NEXT" : event.key === "ArrowLeft" ? "PREVIOUS" :
        event.key === "Enter" ? "CONFIRM" : event.key === "Escape" ? "BACK" : null;
      if (cmd) { event.preventDefault(); commandRef.current(cmd); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const selected = selections[index];
  useScrollToSelected(".need-card.is-selected, .ll-focus-card", phase + index);
  const changeRoom = () => {
    if (!/^\d{1,8}$/.test(draftRoom) || Number(draftRoom) === 0) { setError("Room must be a number with up to 8 digits."); return; }
    setRoom(draftRoom); setEmergencyShortcut(false); setEmergencyArmed(false); setPhase("category"); setLastRequest(null); setPending(false); setError("");
  };
  return <main className={`patient-view ll-app ${offer ? "adaptive-care" : ""}`}>
    <FacePanel lang={lang} action={gazeAction} onGaze={handleGaze} onCare={handleCare} onMood={setMood} onCalibrating={setCalibrating}/>
    <div className="ll-content">
      <header className="ll-header">
        <Brand />
        <div className="ll-header-tools">
          <span className="ll-chip profile-identity">{profile.display_name}</span><span className="ll-chip"><Icon name="bed" size={20}/>{lang === "ar" ? "غرفة" : "Room"} {room}</span>
          <span className="ll-chip ll-control-chip"><Icon name="scan" size={19}/>{lang === "ar" ? "تلقائي" : "Automatic"}</span>
          <label className="lang-select" aria-label="Language"><select value={lang} onChange={e => setLang(e.target.value as Lang)}><option value="en">EN</option><option value="ar">AR</option></select></label>
          <ConnectionPill online={online} lang={lang}/>
        </div>
      </header>

      <section className="ll-page-heading" aria-live="polite">
        <h1>{lang === "ar" ? "التواصل مع المريض" : "Patient communication"}</h1>
        <p>{profileGreeting(profile, lang)}</p><p>{stageTitle}</p>
      </section>

      {phase === "category" || phase === "option" ? (
        <section className="need-grid" dir={lang === "ar" ? "rtl" : "ltr"} aria-label={phase === "category" ? "Patient needs" : "Request details"}>
          {selections.map((item, i) => <button
            type="button" key={item.id}
            data-gaze-index={i} data-gaze-id={item.id}
            className={`need-card ${index === i ? "is-selected" : ""} ${gazedIndex === i ? "is-gazed" : ""} ${phase === "category" && frequent.includes(item.id) ? "is-frequent" : ""} ${"priority" in item && item.priority === "URGENT" ? "need-emergency" : ""}`}
            aria-pressed={index === i}
            onClick={() => setIndex(i)}>
            <span className="need-icon"><CategoryIcon id={phase === "category" ? (item as Category).id : selectedCategory?.id ?? "OTHER"} size={52}/></span>
            <span className="need-name">{title(item,lang)}</span>
            {index === i && <span className="sr-only">Selected</span>}
          </button>)}
        </section>
      ) : null}

      {phase === "review" && selectedCategory && selectedOption && <section className="ll-focus-card" dir={lang === "ar" ? "rtl" : "ltr"}>
        <span className="focus-icon"><CategoryIcon id={selectedCategory.id} size={67}/></span>
        <div className="focus-body"><span className="mini-label">{lang === "ar" ? "الطلب المحدد" : "Selected request"}</span><h2>{title(selectedCategory,lang)}</h2><p>{title(selectedOption,lang)}</p>{selectedCategory.priority !== "NORMAL" && <Pill tone={selectedCategory.priority}>{lang === "ar" ? "عاجل" : selectedCategory.priority}</Pill>}</div>
        {emergencyShortcut && <p className="warn-text" role="status">{lang === "ar" ? (selectedCategory.id === "EMERGENCY" ? "تم التعرف على إشارة الطوارئ. لم يُرسل الطلب بعد." : "تم التعرف على حركة استدعاء الممرضة. لم يُرسل الطلب بعد.") : (selectedCategory.id === "EMERGENCY" ? "Emergency gesture detected. No request has been sent yet." : "Call nurse gesture detected. No request has been sent yet.")}</p>}
        {selectedCategory.id === "EMERGENCY" && <p className="warn-text">{lang === "ar" ? (emergencyArmed ? "أكد مرة أخرى لإرسال الطلب العاجل." : "طلب عاجل: يلزم تأكيدان.") : (emergencyArmed ? "Confirm again to send this urgent request." : "Urgent request: two confirmations required.")}</p>}
        {emergencyShortcut && <button type="button" className="button button-outline" disabled={pending} onClick={() => execute("BACK")}>{lang === "ar" ? "إلغاء" : "Cancel"}</button>}
        <button type="button" className="button button-primary focus-action" onClick={() => execute("CONFIRM")} disabled={pending}>
          <Icon name="send" size={22}/>{lang === "ar" ? (pending ? "جارٍ الإرسال…" : selectedCategory.id === "EMERGENCY" && !emergencyArmed ? "التأكيد الأول" : "إرسال الطلب") : pending ? "Sending…" : selectedCategory.id === "EMERGENCY" && !emergencyArmed ? "First confirmation" : "Send request"}
        </button>
      </section>}

      {phase === "sent" && <section className="ll-focus-card ll-sent-card" aria-live="polite">
        <span className="focus-icon sent-icon"><Icon name="check-circle" size={66}/></span>
        <div className="focus-body"><span className="mini-label">{lang === "ar" ? "حالة الطلب" : "Request status"}</span><h2>{lastRequest ? ((lang === "ar" ? statusArabic : statusText)[lastRequest.status] || lastRequest.status) : "Sending…"}</h2><p>{lastRequest ? `${title(categories.find(c => c.id === lastRequest.category) ?? { en: lastRequest.category, ar: lastRequest.category }, lang)} · ${voiceRequestDetails(lastRequest, lang)}` : "Connecting to the nurse"}</p>{lastRequest && (lastRequest.status === "SENT" || lastRequest.status === "RECEIVED") && waitingMinutes(lastRequest) >= 1 && <p className="warn-text" role="status">{lang === "ar" ? "ما زلنا ننتظر رد الممرضة." : "Still waiting for a nurse to accept."}</p>}{alreadySent && <p className="warn-text" role="status">{lang === "ar" ? "هذا الطلب مُرسل بالفعل وما زال مفتوحًا." : "You already sent this request. It is still open."}</p>}</div>
        {lastRequest && <div className="status-steps">{["SENT", "RECEIVED", "ACKNOWLEDGED", "RESOLVED"].map((step,i)=><span className={`status-step ${["SENT", "RECEIVED", "ACKNOWLEDGED", "RESOLVED"].indexOf(lastRequest.status) >= i ? "done" : ""}`} key={step}>{(lang === "ar" ? statusArabic : statusText)[step]}</span>)}</div>}
        <button className="button button-primary focus-action" onClick={() => {setPhase("category");setIndex(0);setPending(false);}}><Icon name="refresh" size={20}/>{lang === "ar" ? "طلب جديد" : "New request"}</button>
      </section>}

      {error && <div className="error" role="alert">{error}</div>}
      {offer && phase === "category" && <div className="leave-note care-offer" role="alert" dir={lang === "ar" ? "rtl" : "ltr"}>
        {offerText[lang]}<small>{lang === "ar" ? "👍 تأكيد = نعم  ·  ✊ رجوع = لا، أنا بخير" : "👍 Confirm = Yes  ·  ✊ Back = No, I'm OK"}</small>
      </div>}
      {leave.asking && <div className="leave-note" role="status">{lang === "ar" ? "للخروج، كرر حركة الرجوع." : "Move Back again to leave this page."}</div>}
      <GestureBar onCommand={execute} lang={lang}/>
      <p className="ll-safety-note">{lang === "ar" ? "لايف لينك لا يحل محل نظام استدعاء الممرضات في المستشفى." : "LifeLink does not replace the hospital nurse-call system."}</p>
    </div>
  </main>;
}

function NursePortal({profile}: {profile: Profile}) {
  useClock();
  const leave = useLeaveTwice();
  const [online, setOnline] = useState(false);
  const [received, setRequests] = useState<LifeLinkRequest[]>([]);
  // The nurse page is in English, so show the patient's choice in English too.
  const requests = useMemo(() => received.map(r => ({ ...r, details: voiceRequestDetails(r, "en") })), [received]);
  const [filter, setFilter] = useState<"active" | "resolved">("active");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pending, setPending] = useState<{ id: string; status: "ACKNOWLEDGED" | "RESOLVED" } | null>(null);
  const [error, setError] = useState("");
  const [voiceLanguage, setVoiceLanguage] = useState<Lang>("en");
  const nurseVoice = useLifeLinkVoice(voiceLanguage);
  const voiceLanguageRef = useRef(voiceLanguage);
  voiceLanguageRef.current = voiceLanguage;
  const announcedRequests = useRef<Set<string>>(new Set());
  const connection = useRef<Connection | null>(null);
  const commandRef = useRef<(command: Command) => void>(() => {});
  useEffect(() => {
    setOnline(false);
    // Tell the patient that the request has reached the nurse screen.
    const markReceived = (request: LifeLinkRequest) => {
      if (request.status === "SENT") client.send({ type: "status_update", request_id: request.id, status: "RECEIVED" });
    };
    const client = openLifeLink("nurse", "station", "en", (message: ServerMessage) => {
      if (message.type === "request_list") { setRequests(message.requests ?? []); message.requests?.forEach(markReceived); }
      if (message.type === "request_new" && message.request) markReceived(message.request);
      if (
        message.type === "input_event" &&
        message.room === "station" &&
        message.source === "auto" &&
        message.command && message.command !== "EMERGENCY_SHORTCUT" && message.command !== "CALL_NURSE_SHORTCUT"
      ) {
        commandRef.current(message.command);
      }
      if (message.request && (message.type === "request_new" || message.type === "status_updated")) {
        const request = message.request;
        setRequests(cur => upsert(cur, request));
        setPending(current => current?.id === request.id ? null : current);
        if (message.type === "request_new" && !announcedRequests.current.has(request.id)) {
          announcedRequests.current.add(request.id);
          const requestText = voiceRequestDetails(request, voiceLanguageRef.current);
          const urgent = request.priority === "URGENT";
          nurseVoice.speak(voiceLanguageRef.current === "ar"
            ? `${urgent ? "طلب طارئ جديد" : "طلب جديد"} من الغرفة ${request.room}. ${requestText}`
            : `${urgent ? "New urgent request" : "New patient request"} from room ${request.room}. ${requestText}`);
        }
      }
      if (message.type === "error") { setError(message.message || "Server error"); setPending(null); }
    }, setOnline);
    connection.current = client;
    return () => { connection.current = null; client.close(); };
  }, []);

  const active = useMemo(() => sortRequests(requests.filter(r => r.status !== "RESOLVED")), [requests]);
  const resolved = useMemo(() => [...requests.filter(r => r.status === "RESOLVED")].sort((a,b) => Date.parse(b.updated_at) - Date.parse(a.updated_at)), [requests]);
  const shown = filter === "active" ? active : resolved;
  const selected = shown.find(item => item.id === selectedId) || shown[0] || null;
  const act = selected && selected.status !== "RESOLVED" ? (selected.status === "ACKNOWLEDGED" ? "RESOLVED" : "ACKNOWLEDGED") : null;
  const urgent = active.filter(r => r.priority === "URGENT").length;
  const high = active.filter(r => r.priority === "HIGH").length;

  function execute(command: Command) {
    if (pending) {
      if (command === "BACK") setPending(null);
      if (command === "CONFIRM") submitPending();
      return;
    }
    if (command === "BACK") { leave.back(); return; }
    leave.stay();
    if ((command === "NEXT" || command === "PREVIOUS") && shown.length) {
      const i = selected ? shown.findIndex(item => item.id === selected.id) : 0;
      const next = (i + (command === "NEXT" ? 1 : -1) + shown.length) % shown.length;
      setSelectedId(shown[next].id);
    }
    if (command === "CONFIRM" && selected && act) {
      setPending({ id: selected.id, status: act });
    }
  }
  commandRef.current = execute;
  useScrollToSelected(".care-item.is-selected", selectedId);
  function submitPending() {
    if (!pending) return;
    try { connection.current?.send({ type: "status_update", request_id: pending.id, status: pending.status });
      if (!connection.current) throw new Error("Bridge is offline");
      setError(""); setPending(null);
    } catch (e) { setError((e as Error).message); }
  }
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLButtonElement) return;
      const command = event.key === "ArrowRight" ? "NEXT" : event.key === "ArrowLeft" ? "PREVIOUS" : event.key === "Enter" ? "CONFIRM" : event.key === "Escape" ? "BACK" : null;
      if (command) { event.preventDefault(); commandRef.current(command); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return <main className="nurse-view ll-app">
    <div className="ll-content">
      <header className="ll-header"><Brand/><div className="ll-header-tools"><button type="button" className="button" onClick={()=>location.hash="#/patient-controls"}>Patient management</button><span className="ll-chip profile-identity">{profile.display_name}</span><span className="ll-chip"><Icon name="nurse" size={20}/>Nurse station</span><label className="lang-select" aria-label="Voice language"><span>Voice</span> <select value={voiceLanguage} onChange={e => setVoiceLanguage(e.target.value as Lang)}><option value="en">EN</option><option value="ar">AR</option></select></label><ConnectionPill online={online}/></div></header>
      <section className="ll-page-heading"><h1>Care requests</h1><p>{profileGreeting(profile, voiceLanguage)}</p><p>Review and respond to patient requests</p></section>
      <section className="care-summary" aria-label="Request summary">
        <div className="care-count"><Icon name="bell" size={31}/><span>Active</span><strong>{active.length}</strong></div>
        <div className="care-count care-urgent"><Icon name="warning" size={31}/><span>Urgent / High</span><strong>{urgent + high}</strong></div>
        <div className="care-count care-resolved"><Icon name="check-circle" size={31}/><span>Resolved</span><strong>{resolved.length}</strong></div>
      </section>
      <EmergencyAlerts requests={active} online={online} onOpenRequest={(requestId) => { setFilter("active"); setSelectedId(requestId); }}/>
      <section className="care-layout">
        <div className="care-list-panel">
          <div className="care-panel-head"><h2>Incoming requests</h2><div className="care-tabs" aria-label="Requests filter"><button type="button" className={filter === "active" ? "is-active" : ""} onClick={() => {setFilter("active");setSelectedId(null);}}>Active</button><button type="button" className={filter === "resolved" ? "is-active" : ""} onClick={() => {setFilter("resolved");setSelectedId(null);}}>Resolved</button></div></div>
          <div className="care-list">
            {shown.length === 0 ? <div className="care-empty"><Icon name="check-circle" size={51}/><h3>No {filter} requests</h3><p>{online ? "New requests will appear here." : "Waiting for connection…"}</p></div> : shown.map(item => <button type="button" key={item.id} className={`care-item ${selected?.id === item.id ? "is-selected" : ""} ${item.priority === "URGENT" ? "is-urgent" : ""}`} aria-pressed={selected?.id === item.id} onClick={() => setSelectedId(item.id)}>
              <span className="care-item-icon"><CategoryIcon id={item.category} size={42}/></span>
              <span className="care-item-text"><span className="room-label">Room {item.room}</span><strong>{categoryLabel(item.category)}</strong><small>{item.details || "Assistance needed"}{item.status !== "RESOLVED" && ` · Waiting ${waitingMinutes(item)} min`}</small></span>
              <span className="care-item-side"><Pill tone={item.priority}>{item.priority}</Pill><Icon name="arrow-right" size={19}/></span>
            </button>)}
          </div>
        </div>
        <div className="care-detail-panel">
          <div className="care-panel-head"><h2>Selected request</h2></div>
          {selected ? <div className="care-detail-body">
            <div className="detail-feature"><span className="detail-icon"><CategoryIcon id={selected.category} size={62}/></span><div><span className="room-label">Room {selected.room}</span><h3>{categoryLabel(selected.category)}</h3><p>{selected.details || "Assistance needed"}</p></div></div>
            <div className="detail-fields"><div><span><Icon name="warning" size={18}/>Priority</span><Pill tone={selected.priority}>{selected.priority}</Pill></div><div><span><Icon name="check-circle" size={18}/>Status</span><strong>{statusText[selected.status]}</strong></div><div><span><Icon name="hand" size={18}/>Input</span><strong>{selected.input_mode === "hand" ? "Hand" : selected.input_mode === "card" ? "Object" : selected.input_mode === "auto" ? "Camera" : selected.input_mode}</strong></div><div><span><Icon name="clock" size={18}/>Time</span><strong>{timeInCairo(selected.created_at)}</strong></div></div>
            <div className="detail-actions">
              {act ? <button type="button" className={`button ${act === "RESOLVED" ? "button-primary" : "button-outline"}`} onClick={() => setPending({id:selected.id,status:act})}><Icon name="check" size={23}/>{act === "ACKNOWLEDGED" ? "Acknowledge" : "Mark resolved"}</button> : <div className="care-done"><Icon name="check-circle" size={22}/>Request resolved</div>}
            </div>
          </div> : <div className="care-empty"><Icon name="nurse" size={50}/><h3>No request selected</h3><p>Patient requests will appear here.</p></div>}
        </div>
      </section>
      <HospitalMap requests={active} online={online} selectedRoom={selected?.room ?? null} onSelectRequest={(requestId) => { setFilter("active"); setSelectedId(requestId); }}/>
      {error && <div className="error" role="alert">{error}</div>}
      {leave.asking && <div className="leave-note" role="status">Move Back again to leave the nurse station.</div>}
      <GestureBar onCommand={execute}/>
      <p className="ll-safety-note">Follow hospital emergency procedures for urgent care.</p>
    </div>
    {pending && <div className="modal-backdrop"><div className="modal" role="dialog" aria-modal="true" aria-label="Confirm nurse action"><span className="modal-icon"><Icon name="check-circle" size={42}/></span><h2>Confirm action</h2><p>Room {requests.find(r => r.id === pending.id)?.room} · {pending.status === "ACKNOWLEDGED" ? "Acknowledge this request?" : "Mark this request as resolved?"}</p><div className="modal-actions"><button className="button button-outline" onClick={() => setPending(null)}>Cancel</button><button className="button button-primary" onClick={submitPending}>Confirm</button></div></div></div>}
  </main>;
}




type Phone = { name: string; mac: string };
const bluetoothApi = "http://127.0.0.1:8000/api/bluetooth";

async function bluetoothRequest<T>(path: string, body?: Phone): Promise<T> {
  const response = await fetch(bluetoothApi + path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : { cache: "no-store" });
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Bluetooth is unavailable.");
  return result as T;
}

function BluetoothScreen() {
  const room = "204";

  const [status, setStatus] = useState<
    "SEARCHING" | "NEARBY" | "OFFLINE" | "BLUETOOTH_OFF"
  >("SEARCHING");

  const [deviceName, setDeviceName] = useState("");
  const [deviceMac, setDeviceMac] = useState("");

  // Phones saved on this laptop, and the ones found by "Add a phone".
  const [phones, setPhones] = useState<Phone[] | null>(null);
  const [adding, setAdding] = useState<"no" | "scanning" | "stopped">("no");
  const [found, setFound] = useState<Phone[]>([]);
  const [problem, setProblem] = useState("");

  useEffect(() => { void bluetoothRequest<Phone[]>("/phones").then(setPhones).catch(() => setStatus("OFFLINE")); }, []);

  const addPhone = () => { setFound([]); setProblem(""); setAdding("scanning"); };

  // Keep searching for a minute: a phone is visible only while its Bluetooth page is open.
  useEffect(() => {
    if (adding !== "scanning") return;
    let stopped = false;
    const search = async () => {
      const end = Date.now() + 60000;
      try {
        for (let round = 0; !stopped && Date.now() < end; round++) {
          const more = await bluetoothRequest<Phone[]>(round === 1 ? "/paired" : "/scan");
          if (!stopped) setFound(before => [...before, ...more.filter(phone => !before.some(p => p.mac === phone.mac))]);
        }
        if (!stopped) setAdding("stopped");
      } catch (error) { if (!stopped) { setProblem((error as Error).message); setAdding("no"); } }
    };
    void search();
    return () => { stopped = true; };
  }, [adding]);

  const savePhone = async (path: "/register" | "/remove", phone: Phone) => {
    try { setPhones(await bluetoothRequest<Phone[]>(path, phone)); setAdding("no"); setProblem(""); }
    catch (error) { setProblem((error as Error).message); }
  };

  useEffect(() => {
    const socket = openLifeLink(
      "patient",
      "0",
      "en",
      (event) => {
        if (
          event.type === "input_event" &&
          event.source === "auto" &&
          event.room === "0" &&
          event.command === "BACK"
        ) {
          window.location.hash = "#/";
        }
      },
      () => {}
    );

    return () => socket.close();
  }, []);

  useEffect(() => {
    if (!phones?.length || adding !== "no") return;
    let stopped = false;
    let checking = false;
    let consecutiveDetections = 0;

    let redirectTimer: ReturnType<typeof setTimeout> | null = null;

    const cancelRedirect = () => {
      if (redirectTimer !== null) {
        clearTimeout(redirectTimer);
        redirectTimer = null;
      }
    };

    const checkBluetooth = async () => {
      if (checking || stopped) return;

      checking = true;

      try {
        const response = await fetch(
          `http://127.0.0.1:8000/api/bluetooth/context/${room}`,
          { cache: "no-store" }
        );

        if (!response.ok) {
          throw new Error("Bluetooth API unavailable");
        }

        const data: {
          room: string;
          status: string;
          device_name?: string | null;
          mac?: string | null;
        } = await response.json();

        if (stopped) return;

        const detected =
          data.room === room &&
          data.status === "NEARBY";

        if (detected) {
          consecutiveDetections++;

          setStatus("NEARBY");
          setDeviceName(data.device_name ?? "");
          setDeviceMac(data.mac ?? "");

          if (
            consecutiveDetections >= 2 &&
            redirectTimer === null
          ) {
            redirectTimer = setTimeout(() => {
              if (!stopped) {
                window.location.hash = "#/patient";
              }
            }, 1500);
          }
        } else {
          consecutiveDetections = 0;
          cancelRedirect();

          setStatus(data.status === "BLUETOOTH_OFF" ? "BLUETOOTH_OFF" : "SEARCHING");
          setDeviceName("");
          setDeviceMac("");
        }
      } catch {
        if (!stopped) {
          consecutiveDetections = 0;
          cancelRedirect();
          setStatus("OFFLINE");
        }
      } finally {
        checking = false;
      }
    };

    void checkBluetooth();

    const interval = setInterval(() => {
      void checkBluetooth();
    }, 1500);

    return () => {
      stopped = true;
      clearInterval(interval);
      cancelRedirect();
    };
  }, [phones, adding]);

  return <main className="setup-screen ll-app"><div className="ll-content setup-content">
    <header className="ll-header"><Brand/><span className="ll-chip"><Icon name="bed" size={18}/>Room {room}</span></header>
    <section className="ll-page-heading"><h1>Connect your device</h1><p>Finding your room automatically</p></section>
    <div className={`setup-center-card ${status === "NEARBY" ? "is-ready" : ""}`}>
      <span className="setup-main-icon"><Icon name="bluetooth" size={70}/></span>
      {adding !== "no" ? <><h2>Add your phone</h2><ol className="phone-steps"><li>On the phone, open <b>Settings → Bluetooth</b>.</li><li>Leave that page open, with the screen on.</li><li>Choose your phone here when it appears.</li></ol><div className="phone-list">{found.map(phone => <button key={phone.mac} type="button" className="button button-outline phone-row" onClick={() => void savePhone("/register", phone)}><b>{phone.name}</b><small>{phone.mac}</small></button>)}</div>{adding === "scanning" ? <span className="setup-state"><span className="setup-spinner"/>Searching…</span> : <span className="setup-state">Search finished</span>}</>
      : status === "OFFLINE" ? <><h2>Connection unavailable</h2><p>Checking the Bluetooth service…</p><span className="setup-state">Reconnecting</span></>
      : phones?.length === 0 ? <><h2>No phone added yet</h2><p>Add the phone once. After that, it is found by its MAC address.</p></>
      : status === "NEARBY" ? <><h2>Device connected</h2><p>{deviceName}<br/><small>MAC {deviceMac}</small></p><span className="setup-state is-online"><Icon name="check" size={20}/>Opening patient screen…</span></>
      : status === "BLUETOOTH_OFF" ? <><h2>Bluetooth is off</h2><p>Turn on Bluetooth on this laptop.</p></>
      : <><h2>Looking for your device</h2><p>Keep your phone nearby with Bluetooth on</p><span className="setup-state"><span className="setup-spinner"/>Searching…</span></>}
      {problem && <p className="warn-text" role="alert">{problem}</p>}
      {adding === "no" && !!phones?.length && <div className="phone-list">{phones.map(phone => <div key={phone.mac} className="phone-row"><b>{phone.name}</b><small>{phone.mac}</small><button type="button" className="button button-outline" onClick={() => void savePhone("/remove", phone)}>Remove</button></div>)}</div>}
    </div>
    <div className="setup-actions"><button className="button button-outline" onClick={() => window.location.hash = "#/"}><Icon name="back" size={20}/>Back</button>{adding !== "no" && <button className="button button-outline" onClick={() => setAdding("no")}>Cancel</button>}<button className="button button-primary" disabled={adding === "scanning"} onClick={addPhone}>{adding === "stopped" ? "Search again" : "Add a phone"}</button></div>
  </div></main>;
}


export default function App() {
  const [page, setPage] = useState(window.location.hash || "#/");
  const [room, setRoom] = useState("204");
  const [lang, setLang] = useState<Lang>("en");
  const [mood, setMood] = useState(""); // emotion and eye tracking, shown beside the camera
  const [profile, setProfile] = useState<Profile | null>(null);
  const [restoring, setRestoring] = useState(true);
  useEffect(() => {
    let canceled = false;
    const id = savedProfileId();
    if (!id) { setRestoring(false); return; }
    resolveManualProfile(id).then(value => { if (!canceled) setProfile(value); })
      .catch(() => { if (!canceled) saveProfileId(null); })
      .finally(() => { if (!canceled) setRestoring(false); });
    return () => { canceled = true; };
  }, []);
  useEffect(() => {
    const onHash = () => setPage(window.location.hash || "#/");
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const requested = page === "#/patient" || page === "#/bluetooth" ? "patient" : (page === "#/nurse" || page === "#/patient-controls") ? "nurse" : null;
  const valid = requested !== null && profile?.role === requested;
  useEffect(() => {
    if (!restoring && requested && !valid) window.location.hash = "#/";
  }, [restoring, requested, valid]);
  function activateProfile(value: Profile) {
    // Common hand-off from any future trusted identity provider.
    saveProfileId(value.id); setProfile(value); setRoom("204"); setLang("en");
    const next = value.role === "patient" ? "#/bluetooth" : "#/nurse";
    setPage(next); window.location.hash = next;
  }
  if (restoring) return <main className="ll-app"><div className="ll-content" role="status">Loading LifeLink profile…</div></main>;
  const role = valid && page === "#/nurse" ? "nurse" : valid && page === "#/patient" ? "patient" : "welcome";
  return <div data-profile-theme={valid ? profile?.theme : undefined} className="profile-shell">
    {!(valid && page === "#/patient-controls") && <VisionPanel role={role} room={role === "patient" ? room : "0"} profileId={role === "patient" ? profile?.id : undefined} lang={role === "patient" ? lang : "en"} mood={role === "patient" ? mood : ""}/>}
    {valid && profile && page === "#/patient-controls" ? <PatientControls/> : valid && profile && page === "#/bluetooth" ? <BluetoothScreen/> : valid && profile && page === "#/patient" ? <PatientPortal key={profile.id} room={room} setRoom={setRoom} profile={profile} lang={lang} setLang={setLang} setMood={setMood}/> : valid && profile && page === "#/nurse" ? <NursePortal key={profile.id} profile={profile}/> : <WelcomeScreen onProfile={activateProfile}/>}
  </div>;
}
