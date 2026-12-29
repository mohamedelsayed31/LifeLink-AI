import type { ReactNode, SVGProps } from "react";

type IconName = "language" | "heart" | "pain" | "bathroom" | "position" | "water" | "breathing" | "nurse" | "family" | "feelings" | "care" | "emergency" | "yesno" | "other" | "hand" | "object" | "bluetooth" | "arrow-left" | "arrow-right" | "check" | "check-circle" | "send" | "bell" | "clock" | "bed" | "warning" | "close" | "refresh" | "shield" | "scan" | "sparkles" | "wifi" | "thumbs-up" | "back" | "info" | "eye";

type Props = SVGProps<SVGSVGElement> & { name: IconName; size?: number };

// Softer alternative drawings preserve the same medical meaning and labels.
// CSS chooses the visible drawing from the nearest profile theme, including welcome cards.
function SoftDrawing({ name }: { name: IconName }): ReactNode {
  switch (name) {
    case "pain": return <><path d="M12 21 3.8 12.9a5.5 5.5 0 0 1 7.8-7.8l.4.5.4-.5a5.5 5.5 0 0 1 7.8 7.8L12 21Z"/><path d="M4 12h4l2-3.5 3 7 2-3.5h5"/></>;
    case "water": return <><path d="M5.5 5h13l-1.4 14a2.4 2.4 0 0 1-2.4 2H9.3a2.4 2.4 0 0 1-2.4-2L5.5 5Z"/><path d="M6.4 12c2.2-2.4 4.1 2.2 6.3 0s3.7-1.2 4.9-.3M12 1.8v.2"/><path d="M12 3.5 10.7 1.9"/></>;
    case "nurse": return <><circle cx="12" cy="8.5" r="3.7"/><path d="M6.5 5.8V3.5Q12 .8 17.5 3.5v2.3M10.5 3.8h3M12 2.3v3M3.5 21v-2a7 7 0 0 1 7-6.4"/><path d="M13 14.5a2.7 2.7 0 0 1 4 0l.2.3.3-.3a2.7 2.7 0 0 1 3.8 3.8L17.2 22 13 18.3a2.7 2.7 0 0 1 0-3.8Z"/></>;
    case "family": return <><circle cx="6.5" cy="8" r="2.7"/><circle cx="17.5" cy="8" r="2.7"/><path d="M1.5 20v-2a5 5 0 0 1 7-4.6M22.5 20v-2a5 5 0 0 0-7-4.6"/><circle cx="12" cy="13" r="2.4"/><path d="M7.5 22v-1.5a4.5 4.5 0 0 1 9 0V22"/></>;
    case "feelings": return <><circle cx="12" cy="12" r="9"/><path d="M7.5 10q1-1.6 2.1 0m4.8 0q1-1.6 2.1 0M8 14q4 5 8 0"/><path d="M6.1 12.7h.7m10.4 0h.7"/></>;
    case "care": return <><path d="M3 13h18v3a5 5 0 0 1-5 5H8a5 5 0 0 1-5-5Z"/><path d="M9 13V6a3 3 0 0 1 6 0v1M12.5 7h5M15 9.4c-1.1 1.3-1.4 1.9-1.4 2.3a1.4 1.4 0 0 0 2.8 0c0-.4-.3-1-1.4-2.3Z"/></>;
    case "other": return <><path d="M12 3c5.5 0 9.5 3.5 9.5 8.2s-4 8.2-9.5 8.2c-1 0-2-.1-3-.4L4 22l.9-5A7.4 7.4 0 0 1 2.5 11.2C2.5 6.5 6.5 3 12 3Z"/><path d="M7.5 11h.1m4.4 0h.1m4.4 0h.1"/></>;
    case "bed": return <><path d="M3 20V7M21 20v-5a3 3 0 0 0-3-3h-7v6M3 18h18"/><rect x="5" y="10" width="6" height="5" rx="2"/><path d="M15 3c1.1-1.2 2.8-1 3.5.2.7-1.2 2.4-1.4 3.5-.2 1.3 1.4.1 3-3.5 5.5C14.9 6 13.7 4.4 15 3Z"/></>;
    case "bell": return <><path d="M18 9a6 6 0 0 0-12 0c0 3.7-.8 5.3-2 6.5-.6.6-.1 1.5.7 1.5h14.6c.8 0 1.3-.9.7-1.5-1.2-1.2-2-2.8-2-6.5ZM9 20a3.1 3.1 0 0 0 6 0"/><path d="M3 8 2 6m19 2 1-2"/></>;
    default: return null;
  }
}
const softNames = new Set<IconName>(["pain", "water", "nurse", "family", "feelings", "care", "other", "bed", "bell"]);

export function Icon({ name, size = 24, ...props }: Props) {
  let drawing: ReactNode;
  switch (name) {
    case "heart": drawing = <><path d="M20.8 4.6a5.6 5.6 0 0 0-8 0L12 5.4l-.8-.8a5.6 5.6 0 1 0-8 8l8.8 8.5 8.8-8.5a5.6 5.6 0 0 0 0-8Z"/><path d="M4.2 12h4l1.7-3.1 3.1 6.2 1.9-3.1H20"/></>; break;
    case "pain": drawing = <><circle cx="12" cy="5.5" r="3"/><path d="M5 21v-4.1a7 7 0 0 1 14 0V21"/><path d="m19 8-2.6 4h3l-2 4M21.5 11l-1.5 2.4"/></>; break;
    case "bathroom": drawing = <><path d="M9 3h9v7H9zM3 11h18v2a7 7 0 0 1-7 7h-2a7 7 0 0 1-7-7v-2Z"/><path d="M9 20v2h10v-2M4 11V8h5"/></>; break;
    case "position": drawing = <><circle cx="8" cy="8" r="2"/><path d="M4 21V7M4 17h16M20 21v-7H9l-4-4M18 5h4v4M22 5l-7 7"/></>; break;
    case "water": drawing = <><path d="M5 3h14l-1.5 17a2 2 0 0 1-2 1.8h-7A2 2 0 0 1 6.5 20L5 3Z"/><path d="M7 11c2-2 3.6 2 5.6 0 1.7-1.6 3.6.7 4.4 0"/></>; break;
    case "breathing": drawing = <><path d="M12 3v9M12 8c-2 0-3 2-4 4M12 8c2 0 3 2 4 4"/><path d="M9 7c-1-2-3-2-4 0-2.5 3-3.5 8-2.5 11.5C3 21 6 22 8 20.5c2-1.5 2.5-4 2.5-6.5V9M15 7c1-2 3-2 4 0 2.5 3 3.5 8 2.5 11.5C21 21 18 22 16 20.5c-2-1.5-2.5-4-2.5-6.5V9"/></>; break;
    case "nurse": drawing = <><path d="M5 21v-2c0-3.2 3.1-5.5 7-5.5s7 2.3 7 5.5v2"/><circle cx="12" cy="9" r="3.5"/><path d="M6.5 4.2 8 2h8l1.5 2.2M10 3.4h4M12 1.8V5"/></>; break;
    case "family": drawing = <><circle cx="8" cy="7" r="3"/><circle cx="17" cy="8" r="2.6"/><path d="M2 20v-3a6 6 0 0 1 12 0v3M14 14a5.3 5.3 0 0 1 8 4.7V20"/></>; break;
    case "feelings": drawing = <><circle cx="12" cy="12" r="9"/><path d="M8.5 10h.01M15.5 10h.01M8 14.5c1 1.8 2.3 2.5 4 2.5s3-.7 4-2.5"/></>; break;
    case "care": drawing = <><path d="M4 12.5v4.2a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3v-4.2M4 12.5c4-1.7 5.6-3.5 8-3.5s4 1.8 8 3.5M12 5v8M8 9h8"/></>; break;
    case "emergency": case "warning": drawing = <><path d="m10.3 3.8-8 14a2 2 0 0 0 1.7 3h16a2 2 0 0 0 1.7-3l-8-14a2 2 0 0 0-3.4 0Z"/><path d="M12 9v5M12 18h.01"/></>; break;
    case "yesno": case "check-circle": drawing = <><circle cx="12" cy="12" r="9"/><path d="m7.5 12.5 3 3L17 9"/></>; break;
    case "other": drawing = <><path d="M4 4h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-7l-5 4v-4H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Z"/><path d="M7 9h10M7 13h7"/></>; break;
    case "hand": drawing = <><path d="M8 13V5a1.5 1.5 0 0 1 3 0v6-8a1.5 1.5 0 0 1 3 0v8-6a1.5 1.5 0 0 1 3 0v6-4a1.5 1.5 0 0 1 3 0v7c0 5-3 8-8 8h-2c-2 0-3-.7-4-2L2.8 16a1.7 1.7 0 0 1 2.7-2l2.5 2"/></>; break;
    case "object": drawing = <><rect x="4" y="4" width="16" height="16" rx="3"/><path d="m8 13 3 3 5-7M2 9V6a4 4 0 0 1 4-4h3m6 0h3a4 4 0 0 1 4 4v3M2 15v3a4 4 0 0 0 4 4h3m6 0h3a4 4 0 0 0 4-4v-3"/></>; break;
    case "bluetooth": drawing = <><path d="m7 7 10 10-5 4V3l5 4L7 17"/></>; break;
    case "arrow-left": drawing = <><path d="M20 12H4m7-7-7 7 7 7"/></>; break;
    case "arrow-right": drawing = <><path d="M4 12h16m-7-7 7 7-7 7"/></>; break;
    case "check": drawing = <><path d="m4 12 5 5L20 6"/></>; break;
    case "send": drawing = <><path d="m22 2-7 20-4.5-8.5L2 9l20-7ZM10.5 13.5 22 2"/></>; break;
    case "bell": drawing = <><path d="M18 8a6 6 0 0 0-12 0c0 7-3 8-3 9h18c0-1-3-2-3-9ZM10 21h4"/></>; break;
    case "clock": drawing = <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/></>; break;
    case "bed": drawing = <><path d="M3 5v15M3 16h18v4M3 9h14a4 4 0 0 1 4 4v3M7 9V6h4a2 2 0 0 1 2 2v1"/></>; break;
    case "close": drawing = <path d="M5 5 19 19M19 5 5 19"/>; break;
    case "refresh": drawing = <><path d="M20 6v5h-5M4 18v-5h5"/><path d="M5.5 10A7 7 0 0 1 18 7l2 4M4 13l2 4a7 7 0 0 0 12.5-3"/></>; break;
    case "shield": drawing = <><path d="m12 2 9 4v5c0 6-3.7 10-9 11-5.3-1-9-5-9-11V6l9-4Z"/><path d="m8 12 3 3 5-5"/></>; break;
    case "scan": drawing = <><path d="M4 9V5a1 1 0 0 1 1-1h4m6 0h4a1 1 0 0 1 1 1v4m0 6v4a1 1 0 0 1-1 1h-4m-6 0H5a1 1 0 0 1-1-1v-4"/><path d="M5 12h14"/></>; break;
    case "sparkles": drawing = <><path d="m12 2 1.9 6.1L20 10l-6.1 1.9L12 18l-1.9-6.1L4 10l6.1-1.9L12 2ZM19 16l.9 2.1L22 19l-2.1.9L19 22l-.9-2.1L16 19l2.1-.9L19 16Z"/></>; break;
    case "wifi": drawing = <><path d="M2 8c5.5-5 14.5-5 20 0M5 12c4-3.7 10-3.7 14 0M8.5 16c2-1.7 5-1.7 7 0M12 20h.01"/></>; break;
    case "thumbs-up": drawing = <><path d="M7 11v10H4a2 2 0 0 1-2-2v-6a2 2 0 0 1 2-2h3Zm0 0 5-8a2 2 0 0 1 2 2l-.5 5H20a2 2 0 0 1 2 2l-1.5 7a3 3 0 0 1-3 2H7"/></>; break;
    case "back": drawing = <><path d="m9 5-6 7 6 7M3 12h12a6 6 0 0 1 6 6"/></>; break;
    case "language": drawing = <><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3.5 6 3.5 9s-.5 6-3.5 9c-3-3-3.5-6-3.5-9s.5-6 3.5-9Z"/></>; break;
    case "eye": drawing = <><path d="M2 12c2.6-4.6 6-7 10-7s7.4 2.4 10 7c-2.6 4.6-6 7-10 7s-7.4-2.4-10-7Z"/><circle cx="12" cy="12" r="3.2"/></>; break;
    case "info": drawing = <><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.01"/></>; break;
  }
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>{softNames.has(name) ? <><g className="ll-icon-standard" style={{display: "var(--ll-standard-drawing, inline)"}}>{drawing}</g><g className="ll-icon-soft" style={{display: "var(--ll-soft-drawing, none)"}}><SoftDrawing name={name}/></g></> : drawing}</svg>;
}

export function CategoryIcon({ id, size = 60 }: { id: string; size?: number }) {
  const names: Record<string, IconName> = {
    PAIN: "pain", BATHROOM: "bathroom", POSITION: "position", COMFORT: "water",
    BREATHING: "breathing", NURSE: "nurse", FAMILY: "family", FEELINGS: "feelings",
    PERSONAL_CARE: "care", EMERGENCY: "emergency", YES_NO: "yesno", OTHER: "other", LANGUAGE: "language", GAZE: "eye",
  };
  return <Icon name={names[id] ?? "other"} size={size} />;
}
