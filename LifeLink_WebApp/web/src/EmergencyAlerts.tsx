import { useCallback, useEffect, useRef, useState } from "react";
import type { LifeLinkRequest } from "./api/socket";
import { Icon } from "./ui/Icons";

// A VISUAL/AUDIO DEMO ONLY. Never a real clinical escalation or supervisor notification.
const DEMO_ESCALATION_AFTER_MS = 30_000;

type Props = {
  requests: LifeLinkRequest[];
  online: boolean;
  onOpenRequest: (id: string) => void;
};

const awaitingAcknowledgement = (request: LifeLinkRequest) =>
  request.priority === "URGENT" &&
  request.status !== "ACKNOWLEDGED" &&
  request.status !== "RESOLVED";

function playTwoToneAlert(context: AudioContext) {
  const base = context.currentTime + 0.025;
  for (let i = 0; i < 2; i++) {
    const start = base + i * 0.25;
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.type = "sine";
    oscillator.frequency.setValueAtTime(i === 0 ? 780 : 980, start);
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(0.075, start + 0.025);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.18);
    oscillator.connect(gain);
    gain.connect(context.destination);
    oscillator.start(start);
    oscillator.stop(start + 0.19);
  }
}

export default function EmergencyAlerts({ requests, online, onOpenRequest }: Props) {
  // Automatically enabled, without on-screen sound controls.
  const [currentTime, setCurrentTime] = useState(() => Date.now());
  const audioContext = useRef<AudioContext | null>(null);
  const seenUrgentIds = useRef<Set<string>>(new Set());
  const pendingSound = useRef(false);
  const urgentActiveRef = useRef(false);
  const awaiting = requests.filter(awaitingAcknowledgement);
  urgentActiveRef.current = online && awaiting.length > 0;

  // LifeLink automatic sound: no on-screen enable button.
  const attemptAlarm = useCallback(() => {
    if (!pendingSound.current || !urgentActiveRef.current) return;
    try {
      const context = audioContext.current ?? new AudioContext();
      audioContext.current = context;
      const playIfAllowed = () => {
        if (!pendingSound.current || !urgentActiveRef.current || context.state !== "running") return;
        pendingSound.current = false;
        playTwoToneAlert(context);
      };
      if (context.state === "running") playIfAllowed();
      else void context.resume().then(playIfAllowed).catch(() => {
        // Autoplay blocked by browser; keep pending until next real interaction.
      });
    } catch (error) {
      console.warn("LifeLink emergency audio unavailable:", error);
    }
  }, []);

  useEffect(() => {
    const tryUnlock = () => attemptAlarm();
    window.addEventListener("pointerdown", tryUnlock);
    window.addEventListener("keydown", tryUnlock);
    window.addEventListener("touchend", tryUnlock);
    return () => {
      window.removeEventListener("pointerdown", tryUnlock);
      window.removeEventListener("keydown", tryUnlock);
      window.removeEventListener("touchend", tryUnlock);
    };
  }, [attemptAlarm]);

  useEffect(() => {
    if (!online || awaiting.length === 0) pendingSound.current = false;
  }, [online, awaiting.length]);

  useEffect(() => {
    return () => {
      const context = audioContext.current;
      audioContext.current = null;
      if (context && context.state !== "closed") void context.close();
    };
  }, []);

  // One short alert per new urgent request, with no sound-enable step.
  useEffect(() => {
    if (!online) return;
    const newUrgent = requests.filter((request) =>
      awaitingAcknowledgement(request) && !seenUrgentIds.current.has(request.id)
    );
    for (const request of newUrgent) seenUrgentIds.current.add(request.id);
    if (newUrgent.length > 0) {
      pendingSound.current = true;
      attemptAlarm();
    }
  }, [requests, online, attemptAlarm]);

  // Timer only updates this small widget, never the patient's gesture handling.
  useEffect(() => {
    if (!online || awaiting.length === 0) return;
    setCurrentTime(Date.now());
    const timer = setInterval(() => setCurrentTime(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [online, awaiting.length]);

  const overdue = online ? awaiting.filter((request) => {
    const receivedAt = Date.parse(request.created_at);
    return Number.isFinite(receivedAt) &&
      currentTime - receivedAt >= DEMO_ESCALATION_AFTER_MS;
  }) : [];
  const first = awaiting[0];

  return <section className="emg-area" aria-label="Emergency alerts">
    {online && awaiting.length > 0 && <div className="emg-alert" role="alert">
      <div className="emg-main">
        <span className="emg-icon"><Icon name="warning" size={26}/></span>
        <div className="emg-text">
          <strong>Urgent assistance needed</strong>
          <p>{awaiting.length === 1
            ? `Room ${first.room} · ${first.details || first.category.replaceAll("_", " ")}`
            : `${awaiting.length} requests awaiting acknowledgement`}</p>
          <small>Requires nurse acknowledgement</small>
        </div>
        <button type="button" className="emg-view" onClick={() => onOpenRequest(first.id)}>
          View request <Icon name="arrow-right" size={18}/>
        </button>
      </div>
      {overdue.length > 0 && <div className="emg-escalation" role="status">
        <Icon name="bell" size={19}/>
        <span>{overdue.length} request{overdue.length === 1 ? "" : "s"} not acknowledged after 30 seconds.</span>
      </div>}
    </div>}
    {!online && <p className="emg-offline-note">Connection offline — live emergency alerts are unavailable.</p>}
  </section>;
}
