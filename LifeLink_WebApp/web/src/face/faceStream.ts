import { useEffect, useRef, useState } from "react";

export type Expression = "CALIBRATING" | "NEUTRAL" | "HAPPY" | "SAD" | "SURPRISED" | "DISTRESS";
export type FaceSample = {
  face: boolean; camera?: boolean; t?: number;
  expression?: Expression; confidence?: number; raw?: string; baseline?: number;
  gx?: number; gy?: number; lid?: number; yaw?: number; pitch?: number;
  eyes_closed?: boolean; blink?: boolean; blinks?: number; blinks_per_min?: number;
};

const wsUrl = () => {
  const base = (import.meta.env.VITE_BRIDGE_WS_URL as string | undefined) ||
    `${location.protocol === "https:" ? "wss" : "ws"}://${location.hostname}:8000`;
  return `${base}/ws/face`;
};

/** Local-only stream of numbers (expression + eye features) computed by the camera engine. No video leaves the PC. */
export function useFaceStream(onSample: (sample: FaceSample) => void) {
  const [online, setOnline] = useState(false);
  const [sample, setSample] = useState<FaceSample>({ face: false });
  const handler = useRef(onSample);
  handler.current = onSample;
  useEffect(() => {
    let stopped = false;
    let ws: WebSocket | null = null;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let lastUi = 0;
    const connect = () => {
      if (stopped) return;
      ws = new WebSocket(wsUrl());
      ws.onopen = () => !stopped && setOnline(true);
      ws.onmessage = event => {
        if (stopped) return;
        try {
          const value = JSON.parse(event.data) as FaceSample;
          handler.current(value);
          const now = performance.now();
          if (now - lastUi > 150) { lastUi = now; setSample(value); }   // throttle React renders; raw data still goes to handler
        } catch { /* ignore malformed packet */ }
      };
      ws.onerror = () => ws?.close();
      ws.onclose = () => { if (stopped) return; setOnline(false); retry = setTimeout(connect, 2000); };
    };
    connect();
    return () => { stopped = true; if (retry) clearTimeout(retry); ws?.close(); };
  }, []);
  return { online, sample };
}
