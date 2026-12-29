import { useCallback, useEffect, useRef, useState } from "react";
import type { Lang } from "./data/catalog";

// Browser-only text-to-speech. It does not record sound, send data, or alter sockets.
export function useLifeLinkVoice(language: Lang) {
  const [enabled, setEnabled] = useState(true);
  const supported = typeof window !== "undefined" &&
    "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
  const enabledRef = useRef(true);
  const languageRef = useRef(language);
  const utteranceRef = useRef<SpeechSynthesisUtterance | null>(null);
  languageRef.current = language;

  const speak = useCallback((text: string) => {
    if (!enabledRef.current || !text.trim() ||
        typeof window === "undefined" || !supported) return;
    try {
      const synth = window.speechSynthesis;
      synth.cancel(); // Don't build up a queue of stale announcements.
      const utterance = new SpeechSynthesisUtterance(text);
      const locale = languageRef.current === "ar" ? "ar-EG" : "en-US";
      utterance.lang = locale;
      utterance.rate = 0.92;
      utterance.volume = 1;
      const match = synth.getVoices().find(voice =>
        voice.lang.toLowerCase().startsWith(languageRef.current)
      );
      if (match) utterance.voice = match;
      utterance.onend = () => { if (utteranceRef.current === utterance) utteranceRef.current = null; };
      utterance.onerror = () => { if (utteranceRef.current === utterance) utteranceRef.current = null; };
      utteranceRef.current = utterance; // Keep a reference while speaking.
      synth.speak(utterance);
    } catch (error) {
      console.warn("LifeLink voice playback unavailable", error);
    }
  }, [supported]);

  const toggle = useCallback(() => {
    if (!supported) return;
    enabledRef.current = !enabledRef.current;
    setEnabled(enabledRef.current);
    if (enabledRef.current) {
      // Deliberate button click unlocks TTS in browsers that require user activation.
      speak(languageRef.current === "ar" ? "تم تشغيل الصوت" : "Voice enabled");
    } else {
      window.speechSynthesis.cancel();
      utteranceRef.current = null;
    }
  }, [speak, supported]);

  useEffect(() => {
    enabledRef.current = true;
    return () => {
      enabledRef.current = false;
      if (supported) window.speechSynthesis.cancel();
      utteranceRef.current = null;
    };
  }, [supported]);

  return { enabled, supported, speak, toggle };
}

type VoiceToggleProps = {
  enabled: boolean;
  supported: boolean;
  onToggle: () => void;
  language: Lang;
};

export function VoiceToggle({ enabled, supported, onToggle, language }: VoiceToggleProps) {
  return <button type="button" className={`ll-voice-toggle ${enabled ? "is-on" : ""}`}
    aria-pressed={enabled} aria-label={language === "ar" ? "تشغيل أو إيقاف الصوت" : "Toggle voice assistant"}
    disabled={!supported} title={!supported ? "Text-to-speech is unavailable in this browser" : undefined}
    onClick={onToggle}>
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M11 5 6 9H3v6h3l5 4V5Z"/>
      {enabled ? <><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.5 5.5a9 9 0 0 1 0 13"/></>
        : <path d="m16 9 5 6m0-6-5 6"/>}
    </svg>
    {enabled ? (language === "ar" ? "الصوت يعمل" : "Voice on") :
      (language === "ar" ? "تفعيل الصوت" : "Enable voice")}
  </button>;
}
