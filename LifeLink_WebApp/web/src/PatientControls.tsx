import { useEffect, useRef, useState } from "react";
import { listProfiles, newPatientFace, type Profile } from "./api/profiles";
import VisionPanel, { pauseVision } from "./VisionPanel";
import NameKeyboard from "./NameKeyboard";
import CapabilityModel3D from "./CapabilityModel3D";
import "./patient-controls.css";

const api="http://127.0.0.1:8000/api/patient-controls";
const directions=["NEXT","PREVIOUS","CONFIRM","BACK"] as const;
type Direction=typeof directions[number];
const arrows:Record<Direction,string>={NEXT:"→",PREVIOUS:"←",CONFIRM:"↑",BACK:"↓"};
const directionNames:Record<Direction,string>={NEXT:"Right",PREVIOUS:"Left",CONFIRM:"Up",BACK:"Down"};
type Step="capabilities"|"mapping"|"calibration";
const signLabels:Record<string,string>={thumb:"👍 Confirm",fist:"✊ Back",index:"☝ Emergency shortcut",cross:"X Call nurse shortcut"};
type Pair={channel:string;direction:Direction;count:number};
type ChannelPlan=Record<string,Direction[]>;
type Control={patient_id:string;condition:string;channels:string[];signs:string[];mapping:Partial<Record<Direction,Direction>>;channel_directions:ChannelPlan;channel_counts:Record<string,Partial<Record<Direction,number>>>;next_pair:Pair|null;sample_count:number;sample_target:number;ready:boolean;revision?:string;validation?:{correct:number;total:number;by_channel?:Record<string,{correct:number;total:number;passed:boolean}>}};
type Capture={state:string;capture_id?:string;error?:string;recorded?:number};
async function req<T>(path:string,body?:object):Promise<T>{
  const r=await fetch(api+path,body===undefined?{cache:"no-store"}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const x=await r.json();if(!r.ok)throw new Error(typeof x.detail==="string"?x.detail:JSON.stringify(x.detail||"Request failed"));return x as T;
}
export default function PatientControls(){
  const [profiles,setProfiles]=useState<Profile[]>([]),[pid,setPid]=useState(""),[data,setData]=useState<Control|null>(null);
  const [name,setName]=useState(""),[gender,setGender]=useState<"male"|"female">("male");
  const [condition,setCondition]=useState(""),[selected,setSelected]=useState<string[]>([]),[signs,setSigns]=useState<string[]>([]);
  const [mapping,setMapping]=useState<Partial<Record<Direction,Direction>>>({}),[excluded,setExcluded]=useState<ChannelPlan>({});
  const [showPlan,setShowPlan]=useState(false),[calChannel,setCalChannel]=useState("");
  const [dirty,setDirty]=useState(false),[busy,setBusy]=useState(false),[cameraReady,setCameraReady]=useState(false),[captureStarting,setCaptureStarting]=useState(false),[capture,setCapture]=useState<Capture|null>(null),[message,setMessage]=useState(""),[error,setError]=useState("");
  const [deleteTarget,setDeleteTarget]=useState<Profile|null>(null);
  const [nameKeyboard,setNameKeyboard]=useState(false);
  const [step,setStep]=useState<Step>("capabilities"),[registerOpen,setRegisterOpen]=useState(false);
  const [facePhotos,setFacePhotos]=useState(0);
  const captureRef=useRef<string|null>(null);const channelRef=useRef("");const mounted=useRef(false);
  const path=(suffix="")=>`/${encodeURIComponent(pid)}${suffix}`;
  const load=async(id:string)=>{setData(null);setPid(id);setError("");setMessage("");setStep("capabilities");if(!id)return;const d=await req<Control>(`/${encodeURIComponent(id)}`);setData(d);setCondition(d.condition);setSelected(d.channels);setSigns(d.signs);setMapping(d.mapping);setExcluded(Object.fromEntries(d.channels.map(c=>[c,directions.filter(k=>d.mapping[k]&&!d.channel_directions[c]?.includes(k))])));setCalChannel("");setShowPlan(false);setDirty(false);};
  const refresh=async()=>{const p=(await listProfiles()).filter(x=>x.role==="patient");setProfiles(p);return p;};
  useEffect(()=>{mounted.current=true;void refresh().then(()=>{if(mounted.current)setCameraReady(true);}).catch(e=>{if(mounted.current){setCameraReady(true);setError(String(e.message||e));}});return()=>{mounted.current=false;};},[]);
  useEffect(()=>{
    if(capture?.state!=="RECORDING"||!pid)return;
    let cancelled=false;let timer:ReturnType<typeof setTimeout>;
    const poll=async()=>{try{const x=await req<Capture>(path("/capture/status"));if(cancelled)return;
      if(x.capture_id!==captureRef.current){captureRef.current=null;setCapture(null);setError("Capture session was interrupted");return;}
      if(x.state==="COMPLETE"){const d=await req<Control>(path("/capture/save"),{capture_id:x.capture_id});if(cancelled)return;setData(d);setCapture(null);setCalChannel(d.next_pair?.channel||"");setMessage(d.next_pair?`Saved · Next: ${d.next_pair.channel} / ${directionNames[d.next_pair.direction]}`:"All samples complete. Validate and activate the profile.");captureRef.current=null;
        // Same body part: go on with the next direction without another click.
        if(d.next_pair&&d.next_pair.channel===channelRef.current)record(d.next_pair.direction,d.next_pair.channel);}
      else if(x.state==="RECORDING"){setCapture(x);timer=setTimeout(poll,500);}
      else{setCapture(null);setError(x.error||"Capture rejected. Try again.");captureRef.current=null;}
    }catch(e){if(!cancelled){
      try{await req(path("/cancel"),{});}catch{}
      if(cancelled)return;
      captureRef.current=null;setCapture(null);setError(String((e as Error).message));
    }}};timer=setTimeout(poll,500);return()=>{cancelled=true;clearTimeout(timer);};
  },[capture?.state,pid]);
  const run=async(fn:()=>Promise<void>)=>{setBusy(true);setError("");setMessage("");try{await fn();}catch(e){setError(String((e as Error).message||e));}finally{setBusy(false);}};
  const toggle=(items:string[],v:string)=>items.includes(v)?items.filter(x=>x!==v):[...items,v];
  const locked=busy||captureStarting||!!capture||!!deleteTarget||nameKeyboard||!cameraReady;
  const selectedProfile=profiles.find(p=>p.id===pid);
  const canDelete=!!selectedProfile && /^patient-[0-9a-f]{16}$/.test(selectedProfile.id); 
  const removePatient=()=>void run(async()=>{
    const target=deleteTarget;
    if(!target||target.id!==pid)return;
    await req(`/${encodeURIComponent(target.id)}/delete`,{});
    setProfiles(prev=>prev.filter(p=>p.id!==target.id));
    setDeleteTarget(null);
    await load("");
    setCondition("");setSelected([]);setSigns([]);setMapping({});setExcluded({});setCalChannel("");setDirty(false);
    setMessage(`Deleted ${target.display_name} and their calibration.`);
    try{await refresh();}catch{}
  });
  const record=(direction:Direction,channel:string)=>void run(async()=>{
    // The dashboard's pointer camera and calibration use one physical device.
    // Queue the release behind any pending start/reconnect, then acquire it.
    setCaptureStarting(true);
    let paused=false;
    try{
      await pauseVision();
      paused=true;
      const x=await req<Capture>(path("/capture"),{direction,channel});
      captureRef.current=x.capture_id||null;channelRef.current=channel;
      setCapture(x);
    }catch(e){
      // If the capture response was lost, do not leave a recording owning
      // the camera while the pointer is trying to resume.
      if(paused){try{await req(path("/cancel"),{});}catch{}}
      throw e;
    }finally{setCaptureStarting(false);}
  });
  // Mazen's face enrollment. The air cursor lends its camera, as for calibration.
  const takeFace=()=>void run(async()=>{
    setCaptureStarting(true);setFacePhotos(0);
    try{await pauseVision();const x=await newPatientFace("enroll");setFacePhotos(x.photos||0);setMessage("Face saved. Now register the patient.");}
    finally{setCaptureStarting(false);}
  });
  const cancelFace=()=>{if(facePhotos){setFacePhotos(0);void newPatientFace("discard").catch(()=>{});}};
  const activeDirections=directions.filter(d=>mapping[d]);
  const plan:ChannelPlan=Object.fromEntries(selected.map(c=>[c,activeDirections.filter(d=>!excluded[c]?.includes(d))]));
  const planReady=selected.length>0 && selected.every(c=>plan[c].length>0) && activeDirections.every(d=>selected.some(c=>plan[c].includes(d)));
  const sampleCount=data?.sample_count||0;
  const sampleTarget=data?.sample_target||0;
  const coverage=new Set([...Object.values(mapping),...(signs.includes("thumb")?["CONFIRM"]:[]),...(signs.includes("fist")?["BACK"]:[])]);
  const mappingReady=coverage.size===4 && new Set(Object.values(mapping)).size===activeDirections.length;
  const finished=!!data&&!dirty&&sampleTarget>0&&sampleCount===sampleTarget&&!data.next_pair;
  const displayChannel=selected.includes(calChannel)?calChannel:data?.next_pair?.channel||selected[0]||"";
  const savedPlan=data?.channel_directions||{};
  const savedCounts=data?.channel_counts||{};
  const currentDirections=dirty?[]:savedPlan[displayChannel]||[];
  const channelProgress=(c:string)=>({count:Object.values(savedCounts[c]||{}).reduce<number>((n,v)=>n+(v||0),0),total:(savedPlan[c]?.length||0)*5});
  const toggleDirection=(c:string,d:Direction)=>{setExcluded(prev=>({...prev,[c]:prev[c]?.includes(d)?prev[c].filter(x=>x!==d):[...(prev[c]||[]),d]}));setDirty(true);};
  const feminine=selectedProfile?.gender==="female";
  const changeChannel=(channel:string)=>{setSelected(items=>toggle(items,channel));setDirty(true);};
  const saveSetup=()=>void run(async()=>{
    const d=await req<Control>(path("/setup"),{condition,channels:selected,signs,mapping,channel_directions:plan});
    setData(d);setDirty(false);setCalChannel(d.next_pair?.channel||"");setStep("calibration");setMessage("Setup saved. Record five samples for each enabled channel and direction.");
  });
  const navigate=(next:Step)=>{setStep(next);setMessage("");setError("");};
  const stepList:{id:Step;title:string;description:string;complete:boolean}[]=[
    {id:"capabilities",title:"Capabilities",description:selected.length?selected.length+" movement channels":"Select movements",complete:selected.length>0},
    {id:"mapping",title:"Action mapping",description:activeDirections.length?activeDirections.length+" directions assigned":"Assign actions",complete:mappingReady&&!dirty},
    {id:"calibration",title:"Calibration",description:sampleCount+" / "+sampleTarget+" samples",complete:finished},
  ];
  return <main className="ll-app pc-studio-app"><div className={"ll-content pc-shell pc-studio "+(feminine?"pc-feminine":"")}>
    <header className="pc-studio-header">
      <div className="pc-brand"><span className="pc-brand-mark" aria-hidden="true">✚</span><div><span className="pc-brand-title">LifeLink <span>AAC</span></span><small>Assistive communication</small></div></div>
      <div className="pc-header-title"><h1>Patient control studio</h1><p>Personalize the way each patient communicates.</p></div>
      <button type="button" className="pc-btn pc-secondary pc-back" disabled={locked} onClick={()=>location.hash="#/nurse"}>← Nurse station</button>
    </header>
    <div className="pc-camera">
      {cameraReady ? <VisionPanel role="nurse" room="0" management suspended={captureStarting||!!capture}/> : <div className="pc-camera-loading">Connecting to camera…</div>}
    </div>
    {(error||message)&&<div className={"pc-feedback "+(error?"pc-feedback-error":"pc-feedback-ok")} role={error?"alert":"status"}><span aria-hidden="true">{error?"!":"✓"}</span><p>{error||message}</p><button type="button" aria-label="Dismiss message" onClick={()=>{setError("");setMessage("");}}>×</button></div>}
    <div className="pc-workspace">
      <aside className="pc-profile-panel">
        <div className="pc-panel-head"><h2>Patient profile</h2><button type="button" className="pc-icon-button" aria-label={registerOpen?"Close registration":"Register new patient"} title={registerOpen?"Close registration":"Register new patient"} disabled={locked} onClick={()=>{cancelFace();setRegisterOpen(v=>!v);}}>{registerOpen?"−":"+"}</button></div>
        <label className="pc-field">Select patient<select disabled={locked} value={pid} onChange={e=>void run(()=>load(e.target.value))}><option value="">Choose a patient</option>{profiles.map(p=><option key={p.id} value={p.id}>{p.display_name} · {p.id}</option>)}</select></label>
        {selectedProfile&&data ? <div className="pc-patient-summary">
          <div className="pc-avatar" aria-hidden="true">{selectedProfile.display_name.trim().slice(0,2).toUpperCase()||"P"}</div>
          <h3>{selectedProfile.display_name}</h3>
          <span className={"pc-status "+(data.ready?"pc-status-ready":"pc-status-draft")}><i/>{data.ready?"Profile active":"Calibration needed"}</span>
          <dl><div><dt>Patient ID</dt><dd className="pc-id">{pid}</dd></div><div><dt>Theme</dt><dd>{feminine?"Female":"Male"}</dd></div><div><dt>Calibration revision</dt><dd>{data.revision||"Not activated"}</dd></div></dl>
          {canDelete&&<button type="button" className="pc-btn pc-danger-text" disabled={locked} onClick={()=>setDeleteTarget(selectedProfile)}>Delete patient</button>}
        </div>:<div className="pc-profile-empty"><div className="pc-profile-empty-icon">＋</div><p>Select an existing patient or register a demo profile.</p></div>}
        {!registerOpen&&<button type="button" className="pc-btn pc-secondary pc-full" disabled={locked} onClick={()=>setRegisterOpen(true)}>＋ Register patient</button>}
        {registerOpen&&<div className="pc-registration"><h3>New demo patient</h3><label className="pc-field">Display name<input value={name} disabled={locked} readOnly onFocus={()=>setNameKeyboard(true)} onClick={()=>setNameKeyboard(true)} aria-label="Display name" aria-haspopup="dialog" placeholder="Enter name"/></label><label className="pc-field">Profile theme<select value={gender} disabled={locked} onChange={e=>setGender(e.target.value as "male"|"female")}><option value="male">Male</option><option value="female">Female</option></select></label><div className="pc-field">Face recognition (optional)<button type="button" className="pc-btn pc-secondary pc-full" disabled={locked} onClick={takeFace}>{captureStarting?"Look at the camera…":facePhotos?"✓ Face saved · Take again":"Add face"}</button></div><button type="button" className="pc-btn pc-primary pc-full" disabled={locked||!name.trim()} onClick={()=>void run(async()=>{const p=await req<Profile>("/register",{name,gender});const withFace=facePhotos>0;setFacePhotos(0);await refresh();await load(p.id);setName("");setRegisterOpen(false);if(withFace){await newPatientFace("link",{profile_id:p.id});setMessage(`${p.display_name} was added. Identify by face now works for this patient on the first page.`);}})}>Register patient</button><button type="button" className="pc-btn pc-secondary pc-full" disabled={locked} onClick={()=>{cancelFace();setRegisterOpen(false);}}>Cancel</button></div>}
        {data&&<div className="pc-profile-progress"><div><strong>Draft calibration</strong><b>{sampleCount}/{sampleTarget}</b></div><div className="pc-progress-track" role="progressbar" aria-label="Calibration progress" aria-valuenow={sampleCount} aria-valuemax={sampleTarget||1}><span style={{width:(sampleTarget?100*sampleCount/sampleTarget:0)+"%"}}/></div><small>{dirty?"Unsaved setup · save before recording":finished?"All samples collected":data.ready?"Last active profile stays available":"Five samples per channel and direction"}</small></div>}
      </aside>
      <div className="pc-main-panel">
        <nav className="pc-steps" aria-label="Patient configuration steps">
          {stepList.map((item,i)=><button type="button" key={item.id} className={"pc-step "+(step===item.id?"pc-step-current":"")} aria-current={step===item.id?"step":undefined} disabled={!data||locked} onClick={()=>navigate(item.id)}><span className={"pc-step-number "+(item.complete?"pc-step-done":"")}>{item.complete&&step!==item.id?"✓":i+1}</span><span><strong>{item.title}</strong><small>{item.description}</small></span></button>)}
        </nav>
        {data ? <>
          {step==="capabilities"&&<section className="pc-screen" aria-label="Capability assessment">
            <div className="pc-section-head"><div><h2>Capability assessment</h2><p>Select the parts of the body the patient can comfortably move.</p></div><span className="pc-count">{selected.length} selected</span></div>
            <div className="pc-capability-grid">
              <CapabilityModel3D selected={selected} onToggle={changeChannel} disabled={locked} feminine={feminine}/>
              <div className="pc-capability-options">
                <div className="pc-detail-group"><h3>Available controls</h3><div className="pc-chips">{selected.length?selected.map(c=><span key={c} className="pc-chip">{c}<button type="button" aria-label={"Remove "+c} disabled={locked} onClick={()=>changeChannel(c)}>×</button></span>):<span className="pc-muted">Select a joint on the movement map.</span>}</div>
                  <button type="button" className={"pc-object-button "+(selected.includes("Object")?"pc-option-on":"")} aria-pressed={selected.includes("Object")} disabled={locked} onClick={()=>changeChannel("Object")}><span className="pc-object-symbol" aria-hidden="true">▧</span><span><strong>Handheld object</strong><small>Bottle, cup, phone or other tracked object</small></span><b>{selected.includes("Object")?"✓":"+"}</b></button>
                </div>
                <div className="pc-detail-group"><h3>Optional shortcuts</h3><div className="pc-shortcuts">{Object.entries(signLabels).map(([s,l])=><button type="button" key={s} className={"pc-shortcut "+(signs.includes(s)?"pc-option-on":"")} aria-pressed={signs.includes(s)} disabled={locked} onClick={()=>{setSigns(items=>toggle(items,s));setDirty(true);}}><span>{l}</span><b>{signs.includes(s)?"✓":"+"}</b></button>)}</div><small>Enable only movements the patient can safely perform. Finger control reserves index emergency for a different configured hand.</small></div>
                <label className="pc-field">Mobility notes <span className="pc-optional">(optional demo)</span><input value={condition} disabled={locked} onChange={e=>{setCondition(e.target.value);setDirty(true);}} placeholder="Simulated mobility needs"/></label>
              </div>
            </div>
            <div className="pc-section-footer"><p>All selected channels support four directions. Eye gaze and head control require team integration.</p><button type="button" className="pc-btn pc-primary" disabled={locked||!selected.length} onClick={()=>navigate("mapping")}>Continue to mapping →</button></div>
          </section>}
          {step==="mapping"&&<section className="pc-screen" aria-label="Custom action mapping">
            <div className="pc-section-head"><div><h2>Custom action mapping</h2><p>Assign a unique system action to each physical direction.</p></div><button type="button" className="pc-btn pc-secondary" disabled={locked} onClick={()=>{setMapping({NEXT:"NEXT",PREVIOUS:"PREVIOUS",CONFIRM:"CONFIRM",BACK:"BACK"});setDirty(true);}}>Use default mapping</button></div>
            <div className="pc-mapping-grid">{directions.map(d=><div key={d} className="pc-mapping-card"><div className="pc-direction-icon">{arrows[d]}</div><div><h3>{directionNames[d]} movement</h3><small>Physical direction</small></div><label className="pc-field pc-action-select">Assigned action<select aria-label={directionNames[d]+" action"} disabled={locked} value={mapping[d]||""} onChange={e=>{const m={...mapping};if(e.target.value)m[d]=e.target.value as Direction;else delete m[d];setMapping(m);setDirty(true);}}><option value="">Not used</option>{directions.map(a=><option key={a}>{a}</option>)}</select></label></div>)}</div>
            <div className="pc-plan-panel">
              <div className="pc-section-head"><div><h3>Movement channels</h3><p>By default, each selected movement is trained for every mapped direction.</p></div><button type="button" className="pc-btn pc-secondary" disabled={locked} aria-expanded={showPlan} onClick={()=>setShowPlan(v=>!v)}>{showPlan?"Hide directions":"Customize directions"}</button></div>
              {showPlan&&<div className="pc-plan-list">{selected.map(c=><div className="pc-plan-row" key={c}><strong>{c}</strong><div className="pc-plan-directions">{activeDirections.map(d=><button type="button" className={"pc-plan-toggle "+(plan[c].includes(d)?"pc-option-on":"")} aria-label={c+" "+directionNames[d]} aria-pressed={plan[c].includes(d)} key={d} disabled={locked} onClick={()=>toggleDirection(c,d)}><span>{arrows[d]}</span><span>{directionNames[d]}</span><b>{plan[c].includes(d)?"✓":"+"}</b></button>)}</div><small>{plan[c].length*5} samples</small></div>)}</div>}
              <div className="pc-plan-total"><strong>{Object.values(plan).reduce((n,ds)=>n+ds.length,0)} channel/direction pairs</strong><span>{Object.values(plan).reduce((n,ds)=>n+ds.length*5,0)} total samples</span></div>
              {!planReady&&<p className="pc-plan-warning" role="status">Keep at least one direction on each selected channel and at least one channel for every mapped direction.</p>}
            </div>
            <div className="pc-mapping-summary"><span className="pc-count">{coverage.size}/4 navigation actions covered</span><p>Thumb/fist can cover Confirm/Back. Emergency and nurse shortcuts are separate. Changed action mapping clears draft samples; removing a movement only removes its own recordings. The active profile stays intact.</p></div>
            <div className="pc-section-footer"><button type="button" className="pc-btn pc-secondary" disabled={locked} onClick={()=>navigate("capabilities")}>← Capabilities</button><button type="button" className="pc-btn pc-primary" disabled={locked||!mappingReady||!planReady} onClick={saveSetup}>Save & continue →</button></div>
          </section>}
          {step==="calibration"&&<section className="pc-screen" aria-label="Patient Calibration Wizard">
            <div className="pc-section-head"><div><h2>Patient calibration</h2><p>Five consistent samples for each channel and direction, completed in order.</p></div><span className="pc-count">{sampleCount}/{sampleTarget} samples</span></div>
            <div className="pc-cal-progress"><div className="pc-progress-track" role="progressbar" aria-label="Recorded samples" aria-valuenow={sampleCount} aria-valuemax={data.sample_target||1}><span style={{width:(data.sample_target?100*sampleCount/data.sample_target:0)+"%"}}/></div><span>{data.sample_target?Math.round(100*sampleCount/data.sample_target):0}%</span></div>
            {dirty?<div className="pc-feedback pc-feedback-error" role="alert"><span>!</span><p>Save the updated channel/direction plan before recording.</p><button type="button" className="pc-btn pc-secondary" disabled={locked} onClick={()=>navigate("mapping")}>Go to mapping</button></div>:<>
              <div className="pc-channel-tabs" role="group" aria-label="Movement channels">{data.channels.map(c=>{
                const p=channelProgress(c),done=p.total>0&&p.count===p.total,upNext=data.next_pair?.channel===c;
                return <button type="button" className={"pc-channel-tab "+(displayChannel===c?"pc-channel-current ":"")+(done?"pc-channel-done":"")} key={c} disabled={locked} aria-pressed={displayChannel===c} onClick={()=>setCalChannel(c)}><span><strong>{c}</strong><small>{done?"✓ Complete":upNext?"Next to record":"Pending"}</small></span><b>{p.count}/{p.total}</b></button>;
              })}</div>
              {data.next_pair?<div className="pc-next-sample"><div><strong>Next: {data.next_pair.channel} · {arrows[data.next_pair.direction]} {directionNames[data.next_pair.direction]}</strong><small>Sample {data.next_pair.count+1} of 5 · finish this direction before continuing</small></div>{displayChannel!==data.next_pair.channel&&<button type="button" className="pc-btn pc-primary" disabled={locked} onClick={()=>setCalChannel(data.next_pair!.channel)}>Go to next</button>}</div>:finished?<div className="pc-feedback pc-feedback-ok" role="status"><span>✓</span><p>All movement channels are complete. Validate and activate the profile.</p></div>:null}
              <div className="pc-instructions"><b>How to record</b><span>1. Hold still</span><span>2. Move when the arrow appears, then stop</span><span>3. Go back and repeat. The camera counts to 5 and continues with the next direction.</span></div>
              <div className="pc-calibration-grid">{currentDirections.map(d=>{
                const count=savedCounts[displayChannel]?.[d]||0;
                const isNext=data.next_pair?.channel===displayChannel&&data.next_pair.direction===d;
                return <div key={displayChannel+d} className={"pc-cal-card "+(count===5?"pc-cal-complete ":"")+(isNext?"pc-cal-next":"")}>
                  <div className="pc-cal-card-head"><div className="pc-direction-icon">{arrows[d]}</div><div><h3>{directionNames[d]} <span>→</span> {mapping[d]}</h3><small>{count===5?"✓ Samples complete":isNext?"Ready to record":"Waiting for earlier samples"}</small></div><strong className="pc-cal-number">{count}<span>/5</span></strong></div>
                  <div className="pc-cal-dots" aria-label={count+" of 5 samples"}>{Array.from({length:5},(_,i)=><span key={i} className={i<count?"pc-dot-filled":isNext&&i===count?"pc-dot-next":""}>{i<count?"✓":i+1}</span>)}</div>
                  <div className="pc-channel-label"><span>Movement channel</span><strong>{displayChannel}</strong></div>
                  <div className="pc-cal-actions"><button type="button" className={"pc-btn "+(count===5?"pc-secondary":"pc-primary")} disabled={locked||count>=5||!isNext} onClick={()=>record(d,displayChannel)}>{count===5?"✓ Recorded":isNext?"● Start recording":"Locked"}</button><button type="button" className="pc-btn pc-secondary" disabled={locked||!count} onClick={()=>void run(async()=>{const x=await req<Control>(path(`/reset/${d}/${encodeURIComponent(displayChannel)}`),{});setData(x);setCalChannel(x.next_pair?.channel||displayChannel);setMessage("Only this channel and direction were reset.");})}>Reset</button></div>
                </div>;
              })}</div>
              {!currentDirections.length&&<div className="pc-zero"><p>Assign movements before recording samples.</p><button type="button" className="pc-btn pc-secondary" disabled={locked} onClick={()=>navigate("mapping")}>Set up mapping</button></div>}
            </>}
            {capture&&<div className="pc-recording" role="status"><span className="pc-recording-dot"/><strong>Recording {capture.recorded??0} of 5 — follow the camera window.</strong><button type="button" className="pc-btn pc-secondary" disabled={busy} onClick={()=>void run(async()=>{await req(path("/cancel"),{});captureRef.current=null;setCapture(null);})}>Cancel recording</button></div>}
            <div className="pc-section-footer"><button type="button" className="pc-btn pc-secondary" disabled={locked} onClick={()=>navigate("mapping")}>← Mapping</button><button type="button" className="pc-btn pc-primary" disabled={locked||!finished} onClick={()=>void run(async()=>{const x=await req<Control>(path("/activate"),{});setData(x);setMessage(`Activated · held-out samples ${x.validation?.correct}/${x.validation?.total} across ${Object.keys(x.validation?.by_channel||{}).length} movement channels. Select this patient from the welcome screen.`);})}>Validate & activate profile</button></div><p className="pc-small-note">Template consistency is not clinical accuracy. Test every command live before using shortcuts.</p>
          </section>}
        </>:<section className="pc-screen pc-empty-screen"><div className="pc-empty-visual" aria-hidden="true"><span>＋</span><span>✚</span><span>↔</span></div><h2>Start with a patient profile</h2><p>Select a patient on the left or register a new demo profile to configure movement, action mapping and personalized calibration.</p><button type="button" className="pc-btn pc-primary" disabled={locked} onClick={()=>setRegisterOpen(true)}>Register patient</button></section>}
      </div>
    </div>
    <footer className="pc-studio-footer"><span>Supervised demo · Do not enter real medical records.</span><span>Air cursor pauses during recording and resumes afterward. Uncalibrated patients use manual controls.</span></footer>
    {nameKeyboard&&<NameKeyboard initialValue={name} onDone={value=>{setName(value);setNameKeyboard(false);}} onCancel={()=>setNameKeyboard(false)}/>}
    {deleteTarget&&<div className="modal-backdrop pc-delete-overlay"><div className="modal pc-delete-modal" role="dialog" aria-modal="true" aria-label="Delete patient"><h2>Delete patient?</h2><p><strong>{deleteTarget.display_name}</strong> and their saved movement calibration will be permanently removed. Previous care requests will remain.</p>{error&&<p className="pc-feedback-error" role="alert">{error}</p>}<div className="modal-actions"><button type="button" className="pc-btn pc-secondary" disabled={busy} onClick={()=>setDeleteTarget(null)}>Cancel</button><button type="button" className="pc-btn pc-danger" disabled={busy} onClick={removePatient}>{busy?"Deleting…":"Delete permanently"}</button></div></div></div>}
  </div></main>;
}
