import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

export type AirPointer = {
  visible: boolean; seq: number; x?: number; y?: number;
  gesture?: "point" | "scroll" | "none" | "lost";
  holding?: boolean;
  recovery?: "pose" | "missing" | null;
  action_epoch?: number; hand_tracked?: boolean; control_mode?: "point" | "scroll" | "idle";
  scroll_ready?: boolean; scroll_session?: number; scroll_total?: number;
  scroll_direction?: "up" | "down" | "stop"; scroll_rate?: number;
};

const DWELL_MS = 1000;
const MAX_FRAME_GAP = 350;
const VISUAL_GRACE_MS = 750;
const SHORT_POSE_GAP_MS = 250;
const RELEASE_MS = 450;
const RADIUS = 34;
const UNLOCK_DISTANCE = 38;

type Point = { x: number; y: number };
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);

// Independent of React and the camera: only fresh, stable pointing can select.
// A completed selection is locked until a different target is deliberately
// pointed at from a new position, or the pointing pose is released.
export class DwellGate<T> {
  private candidate: T | null = null;
  private anchor: Point | null = null;
  private began = 0;
  private elapsed = 0;
  private pausedAt: number | null = null;
  private lastGood: number | null = null;
  private frames = 0;
  private lock: { target: T; point: Point } | null = null;
  private releaseSince: number | null = null;
  private lastTime: number | null = null;

  private clearCandidate() {
    this.candidate = null;
    this.anchor = null;
    this.began = 0;
    this.elapsed = 0;
    this.pausedAt = null;
    this.lastGood = null;
    this.frames = 0;
  }

  signalLost() {
    // Network stalls or browser blur are not an intentional hand release.
    this.clearCandidate();
    this.releaseSince = null;
    this.lastTime = null;
  }

  pausePose(now: number) {
    // A transient uncertain frame earns no dwell time. Resume only on the
    // same target, within the short gap and spatial tolerance.
    this.releaseSince = null;
    if (!this.candidate || this.lastGood === null || now - this.lastGood > SHORT_POSE_GAP_MS) {
      this.signalLost();
      return;
    }
    if (this.pausedAt === null) this.pausedAt = now;
    this.lastTime = now;
  }

  update(now: number, point: Point | null, target: T | null, radius = RADIUS): { progress: number; select: T | null } {
    if (this.lastTime === null || now - this.lastTime > MAX_FRAME_GAP || now < this.lastTime) {
      this.clearCandidate();
      this.releaseSince = null;
    }
    this.lastTime = now;
    const wasPaused = this.pausedAt !== null;
    if ((wasPaused && this.lastGood !== null && now - this.lastGood > SHORT_POSE_GAP_MS)
        || (this.candidate && now - this.began > 2000)) this.clearCandidate();
    this.pausedAt = null;
    if (!point) {
      this.clearCandidate();
      if (this.releaseSince === null) this.releaseSince = now;
      if (now - this.releaseSince >= RELEASE_MS) this.lock = null;
      return { progress: 0, select: null };
    }
    this.releaseSince = null;
    if (this.lock) {
      if (target === this.lock.target || distance(point, this.lock.point) < UNLOCK_DISTANCE) {
        this.clearCandidate();
        return { progress: 0, select: null };
      }
      this.lock = null;
    }
    if (!target) {
      this.clearCandidate();
      return { progress: 0, select: null };
    }
    if (target !== this.candidate || !this.anchor || distance(point, this.anchor) > radius) {
      this.candidate = target;
      this.anchor = point;
      this.began = now;
      this.lastGood = now;
      this.elapsed = 0;
      this.frames = 1;
      return { progress: 0, select: null };
    }
    this.frames++;
    if (!wasPaused && this.lastGood !== null) this.elapsed += Math.max(0, now - this.lastGood);
    this.lastGood = now;
    const progress = Math.min(1, this.elapsed / DWELL_MS);
    if (progress >= 1 && this.frames >= 4) {
      this.lock = { target, point: { ...point } };
      this.clearCandidate();
      return { progress: 1, select: target };
    }
    return { progress, select: null };
  }
}


// Cumulative camera movement survives dropped polls. New sessions and stale
// connections never replay movement that happened before acquisition.
export class ScrollDelta {
  private session: number | null = null;
  private total = 0;
  private at: number | null = null;
  reset() { this.session = null; this.total = 0; this.at = null; }
  update(now: number, session: number, total: number): number {
    if (!Number.isFinite(session) || !Number.isFinite(total)) {
      this.reset();
      return 0;
    }
    if (this.session !== session || this.at === null || now - this.at > MAX_FRAME_GAP || now < this.at) {
      this.session = session; this.total = total; this.at = now;
      return 0;
    }
    const delta = total - this.total;
    this.at = now;
    this.total = total;
    return Math.max(-.18, Math.min(.18, delta));
  }
}


// The operator releases the pointing pose after entering Patient Management
// or finishing a recording, so a held finger cannot trigger the next button.
export class ReleaseGate {
  ready: boolean;
  private since: number | null = null;
  private last: number | null = null;
  constructor(required: boolean) { this.ready = !required; }
  signalLost() { this.since = null; this.last = null; }
  update(now: number, neutral: boolean): boolean {
    if (this.ready) return true;
    if (this.last === null || now - this.last > MAX_FRAME_GAP || now < this.last) this.since = null;
    this.last = now;
    if (!neutral) this.since = null;
    else {
      if (this.since === null) this.since = now;
      if (now - this.since >= RELEASE_MS) this.ready = true;
    }
    return this.ready;
  }
}

type CursorScope = "nurse" | "welcome";

function controlSurface(scope: CursorScope) {
  if (scope === "welcome") {
    return (location.hash === "" || location.hash === "#/" || location.hash === "#/bluetooth")
      && !!document.querySelector(".setup-screen");
  }
  return location.hash === "#/nurse" || location.hash === "#/patient-controls";
}


function scrollAt(point: Point, motion: number, scope: CursorScope) {
  if (!motion || !controlSurface(scope) || !document.hasFocus() || document.visibilityState !== "visible") return;
  const pixels = motion * window.innerHeight * 2.2;
  const dialog = document.querySelector("[role='dialog'][aria-modal='true']");
  let element = document.elementFromPoint(point.x, point.y);
  // Do not scroll behind a confirmation dialog.
  if (dialog && (!element || !dialog.contains(element))) return;
  while (element && element !== document.body && element !== document.documentElement) {
    if (element instanceof HTMLElement && /auto|scroll/.test(getComputedStyle(element).overflowY)
        && element.scrollHeight > element.clientHeight + 2) {
      const canScroll = pixels < 0 ? element.scrollTop > 1 : element.scrollTop + element.clientHeight < element.scrollHeight - 1;
      if (canScroll) {
        element.scrollTop += pixels;
        return;
      }
    }
    if (element === dialog) return;
    element = element.parentElement;
  }
  if (!dialog && document.scrollingElement) document.scrollingElement.scrollTop += pixels;
}

function targetAt(point: Point, scope: CursorScope): Element | null {
  if (!controlSurface(scope) || document.visibilityState !== "visible" || !document.hasFocus()) return null;
  const hit = document.elementFromPoint(point.x, point.y);
  if (!hit) return null;
  let target = hit.closest("button, a[href], [role='button'], select, input:not([type='hidden']), textarea");
  const label = hit.closest("label");
  // Full checkbox tiles are selectable, not just their tiny checkbox.
  if (label instanceof HTMLLabelElement && label.control instanceof HTMLInputElement
      && (label.control.type === "checkbox" || label.control.type === "radio")) target = label;
  else if (!target && label instanceof HTMLLabelElement && label.control) target = label.control;
  const surfaces=scope==="welcome" ? ".setup-screen, .vision-panel, .ll-air-controls, .ll-air-select-dialog" : ".nurse-view, .pc-shell, .vision-panel, .ll-air-controls, .ll-air-select-dialog";
  if (!target || !target.closest(surfaces)) return null;
  const control = target instanceof HTMLLabelElement ? target.control : target;
  if (!control || control.matches(":disabled") || control.hasAttribute("disabled")
      || target.getAttribute("aria-disabled") === "true" || target.closest("[inert]")) return null;
  const dialog = document.querySelector("[role='dialog'][aria-modal='true']");
  if (dialog && !dialog.contains(target)) return null;
  if (target instanceof HTMLAnchorElement && (target.origin !== location.origin || !target.hash.startsWith("#/"))) return null;
  return target;
}

type SelectMenu = {
  element: HTMLSelectElement;
  title: string;
  options: { value: string; label: string; disabled: boolean }[];
};

function selectMenuFor(element: HTMLSelectElement): SelectMenu {
  const label = element.labels?.[0];
  // Use only their direct text to avoid duplicating all the select's options.
  const directLabel = label ? Array.from(label.childNodes).filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent || "").join(" ").trim() : "";
  return {
    element, title: element.getAttribute("aria-label") || directLabel || "Choose an option",
    options: Array.from(element.options).map(option => ({
      value: option.value, label: option.label || option.textContent || option.value,
      disabled: option.disabled || (option.parentElement instanceof HTMLOptGroupElement && option.parentElement.disabled),
    })),
  };
}

type CursorView = Point & {
  progress: number;
  clickable: boolean;
  scrolling?: boolean;
  scrollDirection?: "up" | "down" | "stop";
  holding?: boolean;
  rect: { left: number; top: number; width: number; height: number } | null;
};

export default function AirCursor({ pointer, active, onExit, requireRelease = false, exitLabel = "Classic gestures", scope = "nurse" }: { pointer?: AirPointer; active: boolean; onExit: () => void; requireRelease?: boolean; exitLabel?: string; scope?: CursorScope }) {
  const [view, setView] = useState<CursorView | null>(null);
  const [selectMenu, setSelectMenu] = useState<SelectMenu | null>(null);
  const [armed, setArmed] = useState(!requireRelease);
  const release = useRef(new ReleaseGate(requireRelease));
  const gate = useRef(new DwellGate<Element>());
  const scroll = useRef(new ScrollDelta());
  const seq = useRef<number | null>(null);
  const epoch = useRef<number | null>(null);
  const freshAt = useRef(0);
  const keepGhost = () => {
    const age = performance.now() - freshAt.current;
    setView(v => v && !v.scrolling && freshAt.current && age <= VISUAL_GRACE_MS
      ? v.holding ? v : { ...v, holding: true, progress: 0, clickable: false, rect: null }
      : null);
  };

  useEffect(() => {
    if (!active) {
      gate.current = new DwellGate<Element>();
      release.current = new ReleaseGate(requireRelease);
      setArmed(!requireRelease);
      setSelectMenu(null);
      scroll.current.reset();
      seq.current = null;
      epoch.current = null;
      freshAt.current = 0;
      setView(null);
      return;
    }
    if (!pointer || !Number.isFinite(pointer.seq) || !document.hasFocus() || document.visibilityState !== "visible") {
      gate.current.signalLost();
      release.current.signalLost();
      scroll.current.reset();
      if (document.hasFocus() && document.visibilityState === "visible") keepGhost();
      else { freshAt.current = 0; setView(null); }
      return;
    }
    if (pointer.seq === seq.current) return; // Never dwell on repeated cached frames.
    seq.current = pointer.seq;
    const now = performance.now();
    freshAt.current = now;
    // Even if a poll skips an unsafe camera frame, its epoch prevents that
    // interval from being silently counted as continuous dwell.
    if (typeof pointer.action_epoch === "number") {
      if (epoch.current !== null && pointer.action_epoch !== epoch.current) {
        gate.current.pausePose(now);
        release.current.signalLost();
        scroll.current.reset();
      }
      epoch.current = pointer.action_epoch;
    }
    if (!release.current.ready) {
      const ready = release.current.update(now, pointer.gesture === "none" || (!pointer.gesture && !pointer.visible));
      setArmed(ready);
      if (!ready) { setView(null); return; }
    }
    if (pointer.holding || pointer.gesture === "lost") {
      // A retained marker guides the operator, but cannot click or scroll.
      if (pointer.holding) gate.current.pausePose(now);
      else gate.current.signalLost();
      release.current.signalLost();
      scroll.current.reset();
      if (pointer.holding && typeof pointer.x === "number" && typeof pointer.y === "number"
          && Number.isFinite(pointer.x) && Number.isFinite(pointer.y)) {
        setView({
          x: Math.max(1, Math.min(window.innerWidth - 2, pointer.x * window.innerWidth)),
          y: Math.max(1, Math.min(window.innerHeight - 2, pointer.y * window.innerHeight)),
          progress: 0, clickable: false, holding: true, rect: null,
        });
      } else setView(null);
      return;
    }
    if (pointer.gesture === "scroll") {
      // A two-finger pose can only scroll. It never starts or continues a click dwell.
      gate.current.signalLost();
      if (!pointer.scroll_ready || typeof pointer.x !== "number" || typeof pointer.y !== "number"
          || !Number.isFinite(pointer.x) || !Number.isFinite(pointer.y)
          || typeof pointer.scroll_session !== "number" || typeof pointer.scroll_total !== "number") {
        scroll.current.reset();
        setView(null);
        return;
      }
      const point = {
        x: Math.max(1, Math.min(window.innerWidth - 2, pointer.x * window.innerWidth)),
        y: Math.max(1, Math.min(window.innerHeight - 2, pointer.y * window.innerHeight)),
      };
      const motion = scroll.current.update(now, pointer.scroll_session, pointer.scroll_total);
      // A late poll may include earlier displacement. Do not replay it
      // after the operator returns to neutral or changes direction.
      const direction = pointer.scroll_direction;
      if (direction === undefined || (direction === "up" && motion < 0) || (direction === "down" && motion > 0)) scrollAt(point, motion, scope);
      setView({ ...point, progress: 0, clickable: false, scrolling: true, scrollDirection: direction, rect: null });
      return;
    }
    scroll.current.reset();
    if (!pointer.visible || typeof pointer.x !== "number" || typeof pointer.y !== "number"
        || !Number.isFinite(pointer.x) || !Number.isFinite(pointer.y)) {
      if (pointer.gesture === "none" || (!pointer.gesture && !pointer.visible)) gate.current.update(now, null, null);
      else gate.current.signalLost();
      setView(null);
      return;
    }
    const point = {
      x: Math.max(1, Math.min(window.innerWidth - 2, pointer.x * window.innerWidth)),
      y: Math.max(1, Math.min(window.innerHeight - 2, pointer.y * window.innerHeight)),
    };
    const target = targetAt(point, scope);
    const rect = target?.getBoundingClientRect();
    // Larger management targets can tolerate modest hand tremor. This
    // never expands the hit-test area or selects a neighbouring button.
    const radius = (requireRelease || scope === "welcome") && rect
      ? Math.min(58, Math.max(RADIUS, Math.min(rect.width, rect.height) * .8))
      : RADIUS;
    const result = gate.current.update(now, point, target, radius);
    setView({
      ...point, progress: result.progress, clickable: !!target,
      rect: rect ? { left: rect.left, top: rect.top, width: rect.width, height: rect.height } : null,
    });
    // Use existing React handlers (including the confirmation dialog), not
    // OS mouse injection, TCP shortcuts, or direct patient request mutations.
    if (result.select && result.select.isConnected && targetAt(point, scope) === result.select) {
      const selected = result.select;
      if (selected instanceof HTMLSelectElement) {
        // Native OS dropdowns cannot be operated by a web-only cursor.
        // Render their real options as normal in-page buttons instead.
        setSelectMenu(selectMenuFor(selected));
      } else if (selected instanceof HTMLTextAreaElement || (selected instanceof HTMLInputElement && selected.type !== "checkbox" && selected.type !== "radio")) {
        selected.focus({preventScroll:true});
      } else if (selected instanceof HTMLElement) selected.click();
      else selected.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true, clientX: point.x, clientY: point.y }));
    }
  }, [active, pointer, requireRelease, scope]);

  useEffect(() => {
    const hide = () => { gate.current.signalLost(); release.current.signalLost(); scroll.current.reset(); freshAt.current = 0; setView(null); };
    const watchdog = window.setInterval(() => {
      const age = performance.now() - freshAt.current;
      if (freshAt.current && age > MAX_FRAME_GAP) {
        gate.current.signalLost();
        release.current.signalLost();
        scroll.current.reset();
        keepGhost();
      }
    }, 90);
    window.addEventListener("blur", hide);
    window.addEventListener("hashchange", hide);
    document.addEventListener("visibilitychange", hide);
    window.addEventListener("resize", hide);
    return () => {
      window.clearInterval(watchdog);
      window.removeEventListener("blur", hide);
      window.removeEventListener("hashchange", hide);
      document.removeEventListener("visibilitychange", hide);
      window.removeEventListener("resize", hide);
    };
  }, []);


  useEffect(() => {
    if (!selectMenu) return;
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setSelectMenu(null); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [selectMenu]);

  function chooseOption(value: string) {
    const element = selectMenu?.element;
    setSelectMenu(null);
    if (!element?.isConnected || element.disabled || !Array.from(element.options).some(o => o.value === value && !o.disabled && !(o.parentElement instanceof HTMLOptGroupElement && o.parentElement.disabled))) return;
    // Use the existing React select's native change event. Its original
    // handler still applies all patient validation and configuration rules.
    if (element.value !== value) {
      element.value = value;
      element.dispatchEvent(new Event("change", {bubbles:true}));
    }
  }

  const controlStyle = {
    border: requireRelease ? "2px solid #a9cbd1" : "1px solid #a9cbd1", borderRadius: 10,
    padding: requireRelease ? "13px 17px" : "10px 13px",
    minHeight: requireRelease ? 56 : undefined,
    background: "#fff", color: "#174d62", fontWeight: 700, fontSize: requireRelease ? 16 : 13,
    boxShadow: "0 3px 14px #102d4026", cursor: "pointer",
  } as const;
  return createPortal(<>
    <div className="ll-air-controls" aria-label="Air cursor controls" style={{
      position: "fixed", right: 12, bottom: 12, zIndex: 1100, display: "flex",
      gap: requireRelease ? 10 : 6, flexWrap: "wrap", justifyContent: "flex-end",
      maxWidth: "calc(100vw - 24px)",
    }}>
      <button type="button" style={controlStyle} onClick={() => window.scrollBy({ top: -window.innerHeight * .65, behavior: "smooth" })}>↑ Scroll</button>
      <button type="button" style={controlStyle} onClick={() => window.scrollBy({ top: window.innerHeight * .65, behavior: "smooth" })}>↓ Scroll</button>
      {!armed && active && <span role="status" style={{...controlStyle, cursor:"default"}}>Lower hand to activate cursor</span>}
      <button type="button" style={controlStyle} onClick={onExit}>{exitLabel}</button>
    </div>
    {selectMenu && active && <div style={{position:"fixed",inset:0,zIndex:2000,background:"#152f4655",display:"grid",placeItems:"center",padding:16}}>
      <div className="ll-air-select-dialog" role="dialog" aria-modal="true" aria-label={selectMenu.title} style={{
        background:"#fff",color:"#18364a",borderRadius:16,width:requireRelease?"min(94vw, 620px)":"min(94vw, 480px)",padding:20,boxSizing:"border-box",boxShadow:"0 10px 40px #102d4040"
      }}>
        <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",gap:12,marginBottom:14}}>
          <strong style={{fontSize:20}}>{selectMenu.title}</strong>
          <button type="button" style={controlStyle} onClick={()=>setSelectMenu(null)}>Cancel</button>
        </div>
        <div style={{maxHeight:"min(60vh, 420px)",overflowY:"auto",display:"grid",gap:requireRelease?12:8,padding:2}}>
          {selectMenu.options.map((option,i)=><button key={i} type="button" disabled={option.disabled} aria-pressed={option.value===selectMenu.element.value}
            style={{...controlStyle,textAlign:"left",fontSize:requireRelease?18:16,minHeight:requireRelease?68:46,whiteSpace:"normal",overflowWrap:"anywhere",opacity:option.disabled ? .45 : 1,background:option.value===selectMenu.element.value?"#e4f6f5":"#fff"}} onClick={()=>chooseOption(option.value)}>{option.label}</button>)}
        </div>
      </div>
    </div>}
    {view && <div aria-hidden="true" style={{ position: "fixed", inset: 0, pointerEvents: "none", zIndex: 2147483000 }}>
      {view.rect && <div style={{
        position: "absolute", ...view.rect, border: requireRelease ? "4px solid #008fa4" : "3px solid #1aa9bc",
        borderRadius: 12, boxShadow: "0 0 0 3px #1aa9bc33",
        boxSizing: "border-box",
      }}>
        {requireRelease && view.progress > 0 && <div style={{
          position:"absolute",left:0,bottom:0,height:5,width:`${view.progress*100}%`,
          borderRadius:4,background:"#08a68f"
        }}/>}
      </div>}
      <div style={{
        position: "absolute", left: view.x, top: view.y, width: requireRelease ? 40 : 46, height: requireRelease ? 40 : 46,
        transform: "translate(-50%, -50%)", borderRadius: "50%",
        opacity: view.holding ? .60 : 1,
        background: view.holding ? "#7b8797" : view.scrolling ? "#146b83" : view.clickable ? `conic-gradient(#18c5b2 ${view.progress*360}deg, #173b54cc 0deg)` : "#173b54cc",
        border: view.holding ? "2px dashed white" : "2px solid white", boxShadow: "0 3px 14px #0005",
        display: "grid", placeItems: "center",
      }}>
        <div style={{ width: requireRelease ? 24 : 30, height: requireRelease ? 24 : 30, borderRadius: "50%", background: "#fff", display: "grid", placeItems: "center" }}>
          {view.scrolling ? <span style={{ color: "#146b83", fontSize: 25, lineHeight: 1, fontWeight: 800 }}>{view.scrollDirection === "up" ? "↑" : view.scrollDirection === "down" ? "↓" : "↕"}</span> : <div style={{ width: 8, height: 8, background: "#146b83", borderRadius: "50%" }}/>} 
        </div>
      </div>
    </div>}
  </>, document.body);
}
