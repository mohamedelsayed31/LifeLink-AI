import { useState, type CSSProperties } from "react";

const MAX_NAME_LENGTH = 80;
const EN = [
  [..."QWERTYUIOP"],
  [..."ASDFGHJKL"],
  [..."ZXCVBNM"],
];
const AR = [
  [..."ضصثقفغعهخح"],
  [..."جشسيبلاتنم"],
  [..."كطئءؤرىةوز"],
  [..."ظدذأإآّ"],
];
const DIGITS = [..."1234567890"];

export function appendName(value: string, text: string) {
  return (value + text).slice(0, MAX_NAME_LENGTH);
}
export function eraseName(value: string) {
  return Array.from(value).slice(0, -1).join("");
}

type Props = { initialValue: string; onDone: (name: string) => void; onCancel: () => void };

const keyStyle: CSSProperties = {
  flex: "1 1 0", minWidth: 0, minHeight: 52, padding: "8px 3px",
  border: "1px solid #c8d6e0", borderRadius: 10, background: "#f7f9fc",
  color: "#17324a", fontSize: "clamp(16px, 2.2vw, 25px)", fontWeight: 700,
  cursor: "pointer", boxShadow: "0 2px 3px #17324a12",
};
const actionStyle: CSSProperties = {
  minHeight: 51, borderRadius: 10, fontWeight: 700, fontSize: 16,
};

export default function NameKeyboard({ initialValue, onDone, onCancel }: Props) {
  const [draft, setDraft] = useState(initialValue.slice(0, MAX_NAME_LENGTH));
  const [lang, setLang] = useState<"en" | "ar">(/\p{Script=Arabic}/u.test(initialValue) ? "ar" : "en");
  const [upper, setUpper] = useState(!initialValue);
  const [symbols, setSymbols] = useState(false);
  const rows = symbols
    ? [DIGITS, ["-", "'", ".", "_", "(", ")", "@", "&", "+"], ["!", "?", ",", "،", ":", "/", "#"]]
    : lang === "en" ? EN.map(row => row.map(letter => upper ? letter : letter.toLowerCase()))
    : AR;
  const add = (key: string) => {
    setDraft(value => appendName(value, key));
    if (!symbols && lang === "en" && upper && /^[A-Z]$/.test(key)) setUpper(false);
  };
  const changeLanguage = (next: "en" | "ar") => { setLang(next); setSymbols(false); };
  return <div className="modal-backdrop" style={{
    position: "fixed", inset: 0, zIndex: 2000, background: "#142c4366",
    display: "grid", placeItems: "center", padding: 12,
  }}>
    <section role="dialog" aria-modal="true" aria-label="Enter patient display name" style={{
      width: "min(96vw, 960px)", maxHeight: "92vh", overflowY: "auto", boxSizing: "border-box",
      padding: "clamp(14px, 2.4vw, 26px)", background: "#fff", borderRadius: 20,
      color: "#17324a", boxShadow: "0 18px 65px #132d4540", display: "grid", gap: 12,
    }} onKeyDown={event => {
      if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); onCancel(); }
      if (event.key === "Enter" && event.target instanceof HTMLInputElement) {
        event.preventDefault(); event.stopPropagation(); onDone(draft.trim());
      }
    }}>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",gap:12,flexWrap:"wrap"}}>
        <div>
          <h2 style={{margin:0,fontSize:"clamp(20px, 2.8vw, 29px)",color:"#17324a"}}>Display name</h2>
          <p style={{margin:"4px 0 0",fontSize:14,color:"#526879"}}>Point and hold for 1 second on a key to type.</p>
        </div>
        <button type="button" className="button button-outline" style={actionStyle} onClick={onCancel}>Cancel</button>
      </div>
      <input autoFocus aria-label="Patient display name preview" type="text" value={draft} maxLength={MAX_NAME_LENGTH}
        onChange={e => setDraft(e.target.value.slice(0,MAX_NAME_LENGTH))} dir="auto" placeholder="Type the patient's name"
        style={{width:"100%",boxSizing:"border-box",minHeight:64,border:"2px solid #b7cbd8",borderRadius:12,padding:"12px 16px",fontSize:"clamp(19px, 2.8vw, 28px)",fontWeight:600,color:"#17324a",background:"#f8fafc"}}/>
      <div style={{display:"flex",alignItems:"center",flexWrap:"wrap",gap:8}}>
        <button type="button" className={lang==="en"&&!symbols?"button button-primary":"button button-outline"}
          aria-pressed={lang==="en"&&!symbols} style={actionStyle} onClick={()=>changeLanguage("en")}>English</button>
        <button type="button" className={lang==="ar"&&!symbols?"button button-primary":"button button-outline"}
          aria-pressed={lang==="ar"&&!symbols} style={actionStyle} onClick={()=>changeLanguage("ar")}>العربية</button>
        <button type="button" className={symbols?"button button-primary":"button button-outline"}
          aria-pressed={symbols} style={actionStyle} onClick={()=>setSymbols(v=>!v)}>{symbols?"ABC":"123 / #+"}</button>
        <span style={{marginLeft:"auto",color:"#526879",fontSize:14,fontVariantNumeric:"tabular-nums"}}>{draft.length}/{MAX_NAME_LENGTH}</span>
      </div>
      <div aria-label={symbols?"Numbers and symbols":"On-screen keyboard"} style={{display:"grid",gap:8}}>
        {rows.map((row,i)=><div key={i} style={{display:"flex",gap:6,justifyContent:"center",width:"100%"}} dir="ltr">
          {row.map(key=><button key={key} type="button" style={keyStyle} disabled={draft.length>=MAX_NAME_LENGTH} onClick={()=>add(key)}>{key}</button>)}
        </div>)}
        <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
          {!symbols&&lang==="en"&&<button type="button" aria-label="Shift case" aria-pressed={upper} className={upper?"button button-primary":"button button-outline"} style={{...actionStyle,flex:"1 1 80px"}} onClick={()=>setUpper(v=>!v)}>⇧ Shift</button>}
          <button type="button" className="button button-outline" style={{...actionStyle,flex:"0 1 100px"}} disabled={!draft} onClick={()=>setDraft("")}>Clear</button>
          <button type="button" className="button button-outline" style={{...actionStyle,flex:"3 1 170px"}} disabled={draft.length>=MAX_NAME_LENGTH} onClick={()=>add(" ")}>Space</button>
          <button type="button" className="button button-outline" style={{...actionStyle,flex:"1 1 130px"}} disabled={!draft} onClick={()=>setDraft(eraseName)}>⌫ Backspace</button>
        </div>
      </div>
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",gap:12,flexWrap:"wrap"}}>
        <small style={{color:"#526879"}}>To repeat a key, move your finger away and return.</small>
        <button type="button" className="button button-primary" style={{...actionStyle,minWidth:160}} onClick={()=>onDone(draft.trim())}>Done ✓</button>
      </div>
    </section>
  </div>;
}
