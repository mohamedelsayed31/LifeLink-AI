import { useCallback, useEffect, useRef, useState } from "react";
import { useFaceStream, type Expression, type FaceSample } from "./face/faceStream";
import { CAL_POINTS, GazeSmoother, featuresOf, fitGaze, predict, type GazeFeatures, type GazeModel, type Point } from "./face/gazeMap";
import type { Option } from "./data/catalog";

/** The options of the "Eye tracking" card, chosen with the same moves as every other option. */
export const gazeOptions: Option[] = [
  { id: "start", en: "Start eye tracking", ar: "تشغيل تتبع العين" },
  { id: "heatmap", en: "Show / hide heatmap", ar: "إظهار / إخفاء الخريطة الحرارية" },
  { id: "save", en: "Save results", ar: "حفظ النتائج" },
  { id: "stop", en: "Stop eye tracking", ar: "إيقاف تتبع العين" },
];
type Props = {
  lang: "en" | "ar";
  /** The chosen option. "n" changes every time, so the same option can be chosen again. */
  action: { id: string; n: number };
  /** Where the patient looks (page pixels), or null when unknown. */
  onGaze: (point: Point | null) => void;
  /** True after the face looked in pain for 3 seconds; false when it passes. */
  onCare: (pain: boolean) => void;
  /** Short text for the camera bar. */
  onMood: (text: string) => void;
  /** True while the patient follows the dots. */
  onCalibrating: (active: boolean) => void;
};

const LABEL: Record<string, { en: string; ar: string }> = {
  CALIBRATING: { en: "⏳ Look at the camera", ar: "⏳ انظر إلى الكاميرا" },
  NEUTRAL: { en: "😐 Neutral", ar: "😐 عادي" },
  HAPPY: { en: "🙂 Happy", ar: "🙂 سعيد" },
  SAD: { en: "😔 Sad", ar: "😔 حزين" },
  SURPRISED: { en: "😮 Surprised", ar: "😮 متفاجئ" },
  DISTRESS: { en: "😣 In pain", ar: "😣 متألم" },
};
const SUSTAIN_MS = 3000, RELEASE_MS = 2000;
const GRID_W = 64, GRID_H = 36;
const SETTLE_MS = 1000, COLLECT_MS = 1300;

type LogRow = { t: number; expression: string; confidence: number; x: number | ""; y: number | ""; blink: number };

/** Blue = looked at a little, red = looked at a lot. */
function Heatmap({ grid }: { grid: React.RefObject<Float32Array> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d"); if (!ctx) return;
    const image = ctx.createImageData(GRID_W, GRID_H);
    const draw = () => {
      const g = grid.current; let max = 0.0001;
      for (let i = 0; i < g.length; i++) if (g[i] > max) max = g[i];
      for (let i = 0; i < g.length; i++) {
        const v = Math.min(1, g[i] / max), o = i * 4;
        // hue 240 (blue) -> 0 (red)
        const h = (1 - v) * 240 / 60, x = 1 - Math.abs((h % 2) - 1), seg = Math.floor(h);
        const [r, gr, b] = [[1, x, 0], [x, 1, 0], [0, 1, x], [0, x, 1], [x, 0, 1]][Math.min(seg, 4)];
        image.data[o] = r * 255; image.data[o + 1] = gr * 255; image.data[o + 2] = b * 255; image.data[o + 3] = v < .04 ? 0 : Math.min(235, 60 + v * 190);
      }
      ctx.putImageData(image, 0, 0);
    };
    draw(); const id = setInterval(draw, 150);
    return () => clearInterval(id);
  }, [grid]);
  return <canvas ref={ref} className="gaze-heatmap" width={GRID_W} height={GRID_H} aria-hidden="true" />;
}

/** Emotion and gaze for the patient page. It has no buttons: the patient uses the "Eye tracking" card. */
export default function FacePanel({ lang, action, onGaze, onCare, onMood, onCalibrating }: Props) {
  const [on, setOn] = useState(false);
  const [cal, setCal] = useState<{ step: number; phase: "settle" | "collect" } | null>(null);
  const [message, setMessage] = useState("");
  const [heat, setHeat] = useState(false);
  const [marker, setMarker] = useState<Point | null>(null);

  const model = useRef<GazeModel | null>(null);
  const calRef = useRef<{ phase: string; step: number; samples: GazeFeatures[][] }>({ phase: "off", step: 0, samples: [] });
  const smoother = useRef(new GazeSmoother());
  const grid = useRef(new Float32Array(GRID_W * GRID_H));
  const log = useRef<LogRow[]>([]);
  const sustain = useRef<{ label: Expression | null; since: number; active: boolean; calmSince: number }>({ label: null, since: 0, active: false, calmSince: 0 });
  const t0 = useRef(performance.now());
  const cb = useRef({ onGaze, onCare, onMood }); cb.current = { onGaze, onCare, onMood };
  const ar = lang === "ar";

  const addHeat = (p: Point) => {
    const cx = (p.x / innerWidth) * GRID_W, cy = (p.y / innerHeight) * GRID_H, g = grid.current;
    for (let y = Math.max(0, Math.floor(cy - 4)); y <= Math.min(GRID_H - 1, Math.ceil(cy + 4)); y++)
      for (let x = Math.max(0, Math.floor(cx - 4)); x <= Math.min(GRID_W - 1, Math.ceil(cx + 4)); x++)
        g[y * GRID_W + x] += Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 3.2);
  };

  const handleSample = useCallback((s: FaceSample) => {
    const now = performance.now();
    // 1) collect samples while the patient looks at a dot
    const c = calRef.current, f = featuresOf(s), usable = s.face && !s.eyes_closed && f;
    if (c.phase === "collect" && usable) c.samples[c.step].push(f);
    // 2) eyes -> place on the screen
    let point: Point | null = null;
    if (model.current && usable && c.phase === "off") {
      const raw = predict(model.current, f);
      point = smoother.current.push({ x: Math.min(innerWidth, Math.max(0, raw.x)), y: Math.min(innerHeight, Math.max(0, raw.y)) });
      addHeat(point); setMarker(point);
    } else if (!s.face) smoother.current.reset();
    cb.current.onGaze(point);
    // 3) a painful face that stays for some seconds
    const st = sustain.current, expr = s.face ? s.expression ?? null : null;
    if (expr !== st.label) { st.label = expr; st.since = now; }
    const care = expr === "DISTRESS";
    // Repeated while the face stays like that, so the page can still offer help when it is back on the cards.
    if (care && now - st.since >= SUSTAIN_MS && c.phase === "off") { st.active = care; cb.current.onCare(care); }
    if (!care) { if (!st.calmSince) st.calmSince = now; if (st.active && now - st.calmSince >= RELEASE_MS && expr !== null) { st.active = false; cb.current.onCare(false); } }
    else st.calmSince = 0;
    // 4) numbers for the experiment, saved only when the patient or nurse chooses "Save results"
    if (s.face && log.current.length < 30000)
      log.current.push({ t: Math.round(now - t0.current), expression: s.expression ?? "", confidence: s.confidence ?? 0, x: point ? Math.round(point.x) : "", y: point ? Math.round(point.y) : "", blink: s.blink ? 1 : 0 });
  }, []);

  const { online, sample } = useFaceStream(handleSample);
  const face = sample.face ? LABEL[sample.expression ?? "CALIBRATING"] : null;
  const mood = !online || sample.camera === false ? "" : (face ? face[lang] : ar ? "👤 لا يوجد وجه" : "👤 No face") + (on ? (ar ? " · 👁️ تتبع العين يعمل" : " · 👁️ Eye tracking on") : "");
  useEffect(() => { cb.current.onMood(mood); }, [mood]);

  // The options of the "Eye tracking" card.
  useEffect(() => {
    if (action.id === "start") {
      if (!sample.face) { setMessage(ar ? "لا يظهر وجهك. انظر إلى الكاميرا وحاول مرة أخرى." : "Your face is not visible. Look at the camera and try again."); return; }
      calRef.current = { phase: "settle", step: 0, samples: CAL_POINTS.map(() => []) };
      model.current = null; setOn(false); setMarker(null); setMessage(""); smoother.current.reset();
      setCal({ step: 0, phase: "settle" });
    }
    if (action.id === "cancel" || action.id === "stop") { calRef.current.phase = "off"; setCal(null); setHeat(false); setMarker(null); model.current = null; setOn(false); }
    if (action.id === "heatmap") { if (on) setHeat(v => !v); else setMessage(ar ? "شغّل تتبع العين أولاً." : "Start eye tracking first."); }
    if (action.id === "save") {
      const rows = ["time_ms,expression,confidence,gaze_x,gaze_y,blink", ...log.current.map(r => `${r.t},${r.expression},${r.confidence},${r.x},${r.y},${r.blink}`)];
      const url = URL.createObjectURL(new Blob([rows.join("\n")], { type: "text/csv" })), a = document.createElement("a");
      a.href = url; a.download = `lifelink_face_gaze_${innerWidth}x${innerHeight}_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.csv`; a.click(); URL.revokeObjectURL(url);
      setMessage(ar ? "تم حفظ النتائج في التنزيلات." : "Results saved in Downloads.");
    }
  }, [action]);
  // Nine dots: wait until the eyes arrive, then collect.
  useEffect(() => {
    onCalibrating(!!cal);
    if (!cal) return;
    const timer = setTimeout(() => {
      if (cal.phase === "settle") { calRef.current.phase = "collect"; setCal({ step: cal.step, phase: "collect" }); return; }
      if (cal.step + 1 < CAL_POINTS.length) { calRef.current.phase = "settle"; calRef.current.step = cal.step + 1; setCal({ step: cal.step + 1, phase: "settle" }); return; }
      calRef.current.phase = "off"; setCal(null);
      const fit = fitGaze(calRef.current.samples, innerWidth, innerHeight);
      if (!fit) { setMessage(ar ? "لم يظهر الوجه بشكل كافٍ. حاول مرة أخرى." : "Your face was not visible enough. Please try again."); return; }
      model.current = fit.model; grid.current.fill(0); setOn(true); console.info(`Gaze calibration: about ${Math.round(fit.meanErrorPx)} px from the dots`);
      setMessage(ar ? "تتبع العين يعمل. انظر إلى بطاقة لمدة ثانية لاختيارها." : "Eye tracking is on. Look at a card for 1 second to select it.");
    }, cal.phase === "settle" ? SETTLE_MS : COLLECT_MS);
    return () => clearTimeout(timer);
  }, [cal]);
  useEffect(() => { if (!message) return; const timer = setTimeout(() => setMessage(""), 6000); return () => clearTimeout(timer); }, [message]);
  useEffect(() => () => { cb.current.onGaze(null); cb.current.onCare(false); cb.current.onMood(""); }, []);

  return <>
    {heat && <Heatmap grid={grid} />}
    {marker && on && !cal && <div className="gaze-dot" style={{ left: marker.x, top: marker.y }} aria-hidden="true" />}
    {cal && <div className="gaze-cal" role="dialog" aria-label="Eye tracking setup" dir={ar ? "rtl" : "ltr"}>
      <div className="gaze-cal-hint">{ar ? "انظر إلى النقطة وحافظ على ثبات رأسك" : "Look at the dot and keep your head still"} · {cal.step + 1} / {CAL_POINTS.length}<small>{ar ? "للإلغاء: حركة الرجوع" : "To cancel: Back"}</small></div>
      <span className={`gaze-cal-dot ${cal.phase}`} style={{ left: `${CAL_POINTS[cal.step].x * 100}%`, top: `${CAL_POINTS[cal.step].y * 100}%` }} />
    </div>}
    {message && !cal && <div className="leave-note" role="status">{message}</div>}
  </>;
}
