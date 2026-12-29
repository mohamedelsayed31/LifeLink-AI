export type Role = "patient" | "nurse";
export type Gender = "male" | "female";
export type Profile = {
  id: string;
  role: Role;
  gender: Gender;
  display_name: string;
  theme: `${Role}-${Gender}`;
};
const endpoint = "http://127.0.0.1:8000/api/profiles";
const storageKey = "lifelink.demo.profileId";
async function read(response: Response) {
  if (!response.ok) throw new Error(`Profile service unavailable (${response.status})`);
  return response.json();
}
export async function listProfiles(): Promise<Profile[]> {
  return read(await fetch(endpoint, {cache: "no-store"}));
}
// The UI consumes a resolved Profile; a future trusted face provider can return
// the same contract. Manual selection is not authentication.
export async function resolveManualProfile(id: string): Promise<Profile> {
  return read(await fetch(`${endpoint}/resolve`, {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({method: "manual", profile_id: id}),
  }));
}
export type FaceResult = {
  identified: boolean;
  profile?: Profile;
  message?: string;
  face?: { user_id: string; distance: number | null };
};
// Face identification (Mazen): the backend lends the camera to face_id/identify.py and
// maps the recognised user to a profile. It selects a profile; it is not authentication.
export async function resolveFaceProfile(): Promise<FaceResult> {
  const response = await fetch(`${endpoint}/face`, {method: "POST"});
  if (!response.ok) {
    let detail = `Face identification unavailable (${response.status})`;
    try { detail = (await response.json()).detail || detail; } catch { /* keep default */ }
    throw new Error(detail);
  }
  return response.json();
}
// New patient in Patient management: take the face photos, then link them to the new profile.
export async function newPatientFace(step: "enroll" | "link" | "discard", body?: object): Promise<{photos?: number}> {
  const response = await fetch(`${endpoint}/face/${step}`, {method: "POST", ...(body ? {headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {})});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Face recognition is not available");
  return data;
}
export function savedProfileId(): string | null {
  try { return sessionStorage.getItem(storageKey); } catch { return null; }
}
export function saveProfileId(id: string | null) {
  try { if (id) sessionStorage.setItem(storageKey, id); else sessionStorage.removeItem(storageKey); } catch { /* storage unavailable */ }
}
export function profileGreeting(profile: Profile, lang: "en" | "ar") {
  if (lang === "en") return `Welcome, ${profile.display_name}`;
  return profile.role === "patient" ? (profile.gender === "male" ? "أهلًا بك، عزيزي المريض" : "أهلًا بكِ، عزيزتي المريضة") : (profile.gender === "male" ? "أهلًا بك، عزيزي الممرض" : "أهلًا بكِ، عزيزتي الممرضة");
}
