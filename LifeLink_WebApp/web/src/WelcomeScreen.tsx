import { useEffect, useRef, useState } from "react";
import { openLifeLink, type Command } from "./api/socket";
import { listProfiles, resolveFaceProfile, resolveManualProfile, type Profile } from "./api/profiles";
import { Icon } from "./ui/Icons";
import { useScrollToSelected } from "./useScrollToSelected";

export default function WelcomeScreen({ onProfile }: { onProfile: (profile: Profile) => void }) {
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [selected, setSelected] = useState(0);
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [faceNote, setFaceNote] = useState("");
  const current = useRef(0);
  const inFlight = useRef(false);
  const mounted = useRef(false);
  const runRef = useRef<(command: Command) => void>(() => {});
  const last = useRef({name: "", at: 0});
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  useEffect(() => {
    let canceled = false;
    setLoading(true); setError("");
    listProfiles().then(items => {
      if (!canceled) { setProfiles(items); current.current = 0; setSelected(0); }
    }).catch(() => { if (!canceled) setError("Profile service is offline. Check the backend and retry."); })
      .finally(() => { if (!canceled) setLoading(false); });
    return () => { canceled = true; };
  }, [retry]);
  useScrollToSelected(".profile-choice.is-selected", selected);
  const choose = (i: number) => { current.current = i; setSelected(i); };
  const enter = async (i: number) => {
    const profile = profiles[i];
    if (!profile || inFlight.current) return;
    inFlight.current = true; setBusy(true); setError("");
    try { const resolved = await resolveManualProfile(profile.id); if (mounted.current) onProfile(resolved); }
    catch { if (mounted.current) setError("Unable to load this profile. Retry when the backend is online."); }
    finally { inFlight.current = false; if (mounted.current) setBusy(false); }
  };
  const identifyByFace = async () => {
    if (inFlight.current || loading) return;
    inFlight.current = true; setBusy(true); setError(""); setFaceNote("Look at the camera…");
    try {
      const result = await resolveFaceProfile();
      if (!mounted.current) return;
      if (result.identified && result.profile) {
        const match = profiles.findIndex(p => p.id === result.profile!.id);
        if (match >= 0) choose(match);
        setFaceNote(`Face recognised: ${result.profile.display_name}`);
        onProfile(result.profile);
      } else setFaceNote(result.message || "Face not recognised. Choose your profile manually.");
    } catch (err) { if (mounted.current) setFaceNote(err instanceof Error ? err.message : "Face identification unavailable. Choose manually."); }
    finally { inFlight.current = false; if (mounted.current) setBusy(false); }
  };
  runRef.current = command => {
    if (inFlight.current || loading || !profiles.length) return;
    const now = Date.now();
    if (last.current.name === command && now - last.current.at < 1000) return;
    last.current = {name: command, at: now};
    if (command === "NEXT" || command === "PREVIOUS") choose((current.current + (command === "NEXT" ? 1 : -1) + profiles.length) % profiles.length);
    if (command === "BACK") choose(0);
    if (command === "CONFIRM") void enter(current.current);
  };
  useEffect(() => {
    const socket = openLifeLink("patient", "0", "en", event => {
      if (event.type === "input_event" && event.source === "auto" && event.room === "0" && event.command && event.command !== "EMERGENCY_SHORTCUT" && event.command !== "CALL_NURSE_SHORTCUT") runRef.current(event.command);
    }, setConnected);
    const onKey = (event: KeyboardEvent) => {
      if (event.repeat || event.target instanceof HTMLButtonElement || event.target instanceof HTMLInputElement) return;
      const command = event.key === "ArrowRight" ? "NEXT" : event.key === "ArrowLeft" ? "PREVIOUS" : event.key === "Enter" ? "CONFIRM" : event.key === "Escape" ? "BACK" : null;
      if (command) { event.preventDefault(); runRef.current(command); }
    };
    window.addEventListener("keydown", onKey);
    return () => { socket.close(); window.removeEventListener("keydown", onKey); };
  }, []);
  return <main className="setup-screen ll-app"><div className="ll-content setup-content">
    <header className="ll-header"><div className="ll-brand"><span className="ll-mark"><Icon name="heart" size={29}/></span><span>LifeLink <b>AAC</b></span></div><span className={`connection ${connected ? "online" : "offline"}`}><i className="connection-dot"/>{connected ? "Live" : "Offline"}</span></header>
    <section className="ll-page-heading"><h1>Welcome to <span className="accent">LifeLink</span></h1><p>Identify by face, or select a demo profile manually</p></section>
    <div className="setup-actions stay-visible"><button className="button" type="button" disabled={loading || busy} onClick={() => void identifyByFace()}><Icon name="scan" size={22}/>{busy && faceNote === "Look at the camera…" ? "Identifying…" : "Identify by face"}</button><button className="button button-primary" type="button" disabled={loading || busy || !profiles.length} onClick={() => void enter(current.current)}><Icon name="check" size={22}/>{busy ? "Loading…" : "Continue"}</button></div>
    <div className="setup-choices profile-choices" role="group" aria-label="Choose demo profile">
      {profiles.map((p, i) => <button key={p.id} data-profile-theme={p.theme} type="button" disabled={busy} className={`setup-choice profile-choice ${selected === i ? "is-selected" : ""}`} aria-pressed={selected === i} onClick={() => choose(i)} onDoubleClick={() => void enter(i)}><span className="setup-choice-icon"><Icon name={p.role === "patient" ? "bed" : "nurse"} size={48}/></span><h2>{p.display_name}</h2><p>{p.role === "patient" ? "Request assistance" : "Respond to requests"}</p></button>)}
    </div>
    {loading && <p role="status">Loading profiles…</p>}
    {faceNote && <p role="status" className="ll-face-note">{faceNote}</p>}
    {error && <div className="error" role="alert">{error} <button type="button" onClick={() => setRetry(r => r + 1)}>Retry</button></div>}
    <p className="ll-safety-note">Use hand, arm or object moves, or point with one finger. Face identification only selects a profile; it is not authentication. Unknown faces use manual selection.</p>
  </div></main>;
}
