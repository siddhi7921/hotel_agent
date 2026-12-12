# Autonomous Hotel Operations Controller

An event-driven Python controller (`hotel_agent.py`) that autonomously manages daily operations for a 20-room, 4-floor hotel (`06:00` to `22:00`) via the Azzurro Hotels REST API.

## Architecture & Key Features

* **Event-Driven State Synchronization:** Incrementally polls `GET /events?after=` to update local `RoomState` and `BookingState` models in real time. Uses field-level locking (`locked_fields`) so stale hourly `GET /bookings` snapshots do not overwrite newer event updates, while triggering an immediate snapshot sync at the top of every hotel hour (`:00`).
* **Rate-Limited & Resilient API Client:** Spaces requests at `0.24s` intervals (~4.1 req/s, safely within the 5 req/s rate limit) and automatically retries transient `429` and `5xx` server errors.
* **Constraint-Based Room Assignment:**
  * Parses booking comments and guest chat messages for mobility needs (`step_free` restricted to Floor 1), room upgrades (`single` -> `double` -> `family`), floor bounds (`minimum_floor` and `excluded_floors`), quiet preferences, and companion proximity.
  * Scores clean candidate rooms to conserve scarce Floor 1 and oversized rooms for guests who need them, and relocates upper-floor-eligible guests off Floor 1 if a `step_free` guest arrives when Floor 1 is full.
* **Cleaning & Maintenance Schedulers:**
  * Dispatches up to 2 cleaners (30 hotel minutes per room) only to unoccupied dirty rooms, prioritizing waiting arrivals, Floor 1/family inventory, and rooms approaching the 4-hour dirty limit.
  * Queues the single repair technician (45 hotel minutes per job) when physical room defects are reported, handling `409` busy-until responses with automatic requeuing.
* **Multilingual Message Triage & Escalation:** Classifies incoming messages into the 8 supported topics (`room_problem`, `noise`, `late_arrival`, `early_checkin`, `refund`, `lost_property`, `safety`, `question`) using word-boundary/multilingual rules with optional LLM JSON fallback, setting `escalate: true` strictly for `refund` or `safety` without promising refunds.
* **Mid-Day Notice Handler & Live CLI:** Automatically processes urgent operational `notice` events to evacuate/block affected rooms or hold clean rooms through the deadline, alongside a non-blocking stdin CLI (`bookings`, `status`, `assign`, `clean`, `repair`, `block`, `hold`, `release`) for live manual intervention.

## Project Structure

```text
.
├── hotel_agent.py      # Main autonomous hotel controller and API client
├── requirements.txt    # Python dependencies (requests)
├── .gitignore          # Excludes runtime logs and environment files
└── README.md           # Project documentation
