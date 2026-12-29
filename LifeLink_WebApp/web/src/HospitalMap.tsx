import { useEffect, useState } from "react";
import type { LifeLinkRequest } from "./api/socket";
import { Icon } from "./ui/Icons";

const TOP_ROOMS = ["201", "202", "203", "204"];
const BOTTOM_ROOMS = ["205", "206", "207", "208"];
const PLAN_ROOMS = [...TOP_ROOMS, ...BOTTOM_ROOMS];

type Props = {
  requests: LifeLinkRequest[];
  online: boolean;
  selectedRoom?: string | null;
  onSelectRequest: (requestId: string) => void;
};

type RoomState = "clear" | "active" | "acknowledged" | "urgent";

function getRoomState(items: LifeLinkRequest[]): RoomState {
  if (!items.length) return "clear";
  if (items.every((item) => item.status === "ACKNOWLEDGED")) return "acknowledged";
  if (items.some((item) => item.priority === "URGENT")) return "urgent";
  return "active";
}

export default function HospitalMap({ requests, online, selectedRoom, onSelectRequest }: Props) {
  const [focusedRoom, setFocusedRoom] = useState<string | null>(null);
  // List selection has precedence: avoid leaving the map focused on a stale room.
  useEffect(() => { setFocusedRoom(null); }, [selectedRoom]);
  // The parent passes only active requests. All statuses and counts come from the server.
  const activeRequests = requests.filter((item) => item.status !== "RESOLVED");
  const otherRooms = [...new Set(activeRequests.map((item) => item.room))]
    .filter((room) => !PLAN_ROOMS.includes(room))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const focus = focusedRoom ?? selectedRoom ?? null;
  const focusedRequests = focus ? activeRequests.filter((item) => item.room === focus) : [];

  const roomButton = (room: string) => {
    const roomRequests = activeRequests.filter((item) => item.room === room);
    const state = getRoomState(roomRequests);
    const statusLabel = !online ? "Disconnected" : state === "urgent" ? "Urgent" :
      state === "acknowledged" ? "Acknowledged" : state === "active" ? "Active" : "No requests";

    return <button
      type="button"
      key={room}
      className={`ward-room ward-room--${online ? state : "offline"} ${focus === room ? "is-focused" : ""}`}
      aria-pressed={focus === room}
      aria-label={`Room ${room}: ${statusLabel}${online && roomRequests.length ? `, ${roomRequests.length} active request${roomRequests.length === 1 ? "" : "s"}` : ""}`}
      onClick={() => setFocusedRoom(room)}
    >
      <span className="ward-room-icon"><Icon name="bed" size={24}/></span>
      <strong>{room}</strong>
      <small>{statusLabel}</small>
      {online && roomRequests.length > 0 && <span className="ward-room-count">{roomRequests.length}</span>}
    </button>;
  };

  return <section className="ward-map" aria-label="Interactive hospital ward map">
    <div className="ward-map-header">
      <div className="ward-map-heading">
        <span className="ward-map-heading-icon"><Icon name="bed" size={23}/></span>
        <div><h2>Ward map</h2><p>Floor 2</p></div>
      </div>
      <span className={`ward-map-live ${online ? "is-online" : ""}`}>
        <span className="ward-map-live-dot"/>{online ? "Live requests" : "Disconnected"}
      </span>
    </div>

    <div className="ward-room-grid" aria-label="Rooms 201 through 204">
      {TOP_ROOMS.map(roomButton)}
    </div>
    <div className="ward-corridor" aria-hidden="true"><span/> Ward corridor <span/></div>
    <div className="ward-room-grid" aria-label="Rooms 205 through 208">
      {BOTTOM_ROOMS.map(roomButton)}
    </div>
    {otherRooms.length > 0 && <>
      <div className="ward-map-extra-label">Other rooms with requests</div>
      <div className="ward-room-grid">{otherRooms.map(roomButton)}</div>
    </>}

    <div className="ward-map-footer">
      <div className="ward-map-legend" aria-label="Map legend">
        <span><i className="ward-legend-dot is-clear"/> No requests</span>
        <span><i className="ward-legend-dot is-active"/> Active</span>
        <span><i className="ward-legend-dot is-urgent"/> Urgent</span>
        <span><i className="ward-legend-dot is-acknowledged"/> Acknowledged</span>
      </div>
    </div>

    {focus && <div className="ward-map-room-detail" aria-live="polite">
      <div className="ward-map-room-detail-label">
        <strong>Room {focus}</strong>
        <span>{online ? `${focusedRequests.length} active request${focusedRequests.length === 1 ? "" : "s"}` : "Connection unavailable"}</span>
      </div>
      {online && focusedRequests.length > 0 ? <div className="ward-map-request-list">
        {focusedRequests.map((item) => <button
          type="button"
          key={item.id}
          className="ward-map-request"
          onClick={() => onSelectRequest(item.id)}
          title="View request in the nurse panel"
        >
          <span>{item.category.replaceAll("_", " ")}</span>
          <small>{item.priority === "URGENT" ? "Urgent" : item.status === "ACKNOWLEDGED" ? "Acknowledged" : "View request"}</small>
          <Icon name="arrow-right" size={17}/>
        </button>)}
      </div> : <span className="ward-map-empty">{online ? "No active requests for this room" : "Reconnect to see current requests"}</span>}
    </div>}
  </section>;
}
