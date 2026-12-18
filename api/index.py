from http.server import BaseHTTPRequestHandler
import json
from urllib.parse import urlparse

from hotel_agent import BookingState, analyze_guest_message, parse_booking_constraints


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps({
                "status": "ok",
                "service": "hotel_agent",
                "capabilities": ["constraint_parser", "multilingual_message_triage"],
            }).encode()
        )

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}

        path = urlparse(self.path).path.rstrip("/")
        if path.endswith("/triage"):
            msg = str(body.get("message", "")).strip()
            if not msg:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "message is required"}).encode())
                return
            topics, reply, needs_repair = analyze_guest_message(msg)
            result = {
                "topics": topics,
                "reply": reply,
                "needs_repair": needs_repair,
                "escalate": ("refund" in topics) or ("safety" in topics),
            }
        else:
            booking = BookingState(
                booking_id=str(body.get("booking_id", "DEMO-101")),
                guest=str(body.get("guest", "Guest")),
                room_type=str(body.get("room_type", "single")),
                children=int(body.get("children", 0) or 0),
                step_free=bool(body.get("step_free", False)),
                comment=str(body.get("comment", "")),
            )
            result = parse_booking_constraints(booking)

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())
