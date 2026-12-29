export type RequestStatus = "SENT" | "RECEIVED" | "ACKNOWLEDGED" | "RESOLVED";
export type Command = "NEXT" | "PREVIOUS" | "CONFIRM" | "BACK";
export type Shortcut = "EMERGENCY_SHORTCUT" | "CALL_NURSE_SHORTCUT";
export type InputSource = "hand" | "card" | "auto";
export type LifeLinkRequest = {
  id: string;
  room: string;
  category: string;
  details: string;
  priority: "URGENT" | "HIGH" | "NORMAL";
  status: RequestStatus;
  created_at: string;
  updated_at: string;
  input_mode: string;
  lang: string;
  user_id: string;
};
export type ServerMessage = {
  type: string;
  request?: LifeLinkRequest;
  requests?: LifeLinkRequest[];
  command?: Command | Shortcut;
  source?: InputSource;
  channel?: string;
  distance?: number;
  room?: string;
  message?: string;
};

const endpoint = (role: "patient" | "nurse", room: string, lang: "en" | "ar", userId: string) => {
  const base = import.meta.env.VITE_BRIDGE_WS_URL ||
    `${location.protocol === "https:" ? "wss" : "ws"}://${location.hostname}:8000`;
  const qs = role === "patient" ? `?lang=${lang}&user_id=${encodeURIComponent(userId)}` : "";
  return `${base}/ws/${role}/${encodeURIComponent(role === "nurse" ? "station" : room)}${qs}`;
};

/** Existing LifeLink FastAPI WebSocket Bridge. No fake request data. */
export function openLifeLink(
  role: "patient" | "nurse",
  room: string,
  lang: "en" | "ar",
  onMessage: (message: ServerMessage) => void,
  onConnection: (online: boolean) => void,
  userId = "Patient_001",
) {
  let current: WebSocket | null = null;
  let stopped = false;
  let retry: ReturnType<typeof setTimeout> | undefined;

  const connect = () => {
    if (stopped) return;
    const ws = new WebSocket(endpoint(role, room, lang, userId));
    current = ws;
    ws.onopen = () => { if (!stopped) onConnection(true); };
    ws.onmessage = (event) => {
      if (stopped) return;
      try { onMessage(JSON.parse(event.data) as ServerMessage); }
      catch { onMessage({ type: "error", message: "Invalid server response" }); }
    };
    ws.onerror = () => ws.close();
    ws.onclose = () => {
      if (stopped) return;
      onConnection(false);
      retry = setTimeout(connect, 2000);
    };
  };
  connect();

  return {
    send(payload: object) {
      if (!current || current.readyState !== WebSocket.OPEN) {
        throw new Error("Bridge is offline. Nothing was sent.");
      }
      current.send(JSON.stringify(payload));
    },
    close() {
      stopped = true;
      if (retry) clearTimeout(retry);
      current?.close();
    },
  };
}
