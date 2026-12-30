"""DM <-> agent wire protocol, version 1. Keep docs/protocol.md in sync."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROTOCOL_VERSION = 1
MAX_EVENTS = 50
MAX_ENTITIES = 60
MAX_STORED_PHOTOS = 32
MAX_ACTIONS = 3
MAX_TEXT = 500
MAX_EXAMINE_TEXT = 2_000
MAX_PHOTO_SUMMARY = 2_000
MAX_STATION_NAME = 80
MAX_EVENT_ID = 64
MAX_PERSONALITY_PRESETS = 16
MAX_PERSONALITY_PRESET_ID = 32
MAX_CREW_MONITOR_ENTRIES = 100
MAX_ALERTS = 100
MAX_ALERT_CAMERAS = 20
MAX_RECORDS = 100
MAX_RECORD_ITEMS = 10
MAX_PAYLOAD_BYTES = 64 * 1024
MAX_STATUS_LINE_LENGTH = 40
CALL_SHUTTLE_REASON_MIN_LENGTH = 12
# Issue #252: the per-tick radio vocabulary the TG serializer accepts for say_radio; each
# entry is bounded like a status line, and lists are capped to keep prompt/dump cost stable.
MAX_RADIO_CHANNEL_LENGTH = 64
MAX_RADIO_CHANNELS = 32
RadioChannel = Annotated[str, Field(
    min_length=1, max_length=MAX_RADIO_CHANNEL_LENGTH,
    description="A channel name exactly as TG's say_radio acceptance check compares it",
)]
MAX_DISPLAY_OPTION_LENGTH = 64

Text = Annotated[str, Field(max_length=MAX_TEXT)]
DisplayOption = Annotated[str, Field(min_length=1, max_length=MAX_DISPLAY_OPTION_LENGTH)]
StatusLine = Annotated[str, Field(max_length=MAX_STATUS_LINE_LENGTH)]
ExamineText = Annotated[str, Field(max_length=MAX_EXAMINE_TEXT)]
PhotoSummary = Annotated[str, Field(max_length=MAX_PHOTO_SUMMARY)]
Ref = Annotated[str, Field(min_length=1, max_length=64)]
EventId = Annotated[
    str, Field(min_length=1, max_length=MAX_EVENT_ID, pattern=r"^[A-Za-z0-9_-]+$")
]
PersonalityPresetId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_PERSONALITY_PRESET_ID,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
    ),
]

Tone = Literal[
    "calm", "warm", "measured", "curious", "upbeat", "steady", "thoughtful", "wry",
    "pensive", "nihilistic"
]
Formality = Literal["formal", "casual", "neutral", "familial", "medieval"]
Verbosity = Literal["concise", "balanced", "meandering"]
Humor = Literal["none", "light", "dry", "punny", "innuendo", "sarcastic", "dark"]
Quirk = Literal[
    "plain-spoken",
    "encouraging",
    "observant",
    "inquisitive",
    "supportive",
    "practical",
    "reflective",
    "understated",
    "caring",
    "flatterer",
    "introspective",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- DM -> agent (POST /tick) ----


class Law(_Model):
    kind: Literal["zeroth", "inherent", "supplied", "hacked", "ion"]
    number: int | None = None
    text: Text


class Status(_Model):
    name: str
    health: float
    max_health: float
    power: Literal["normal", "backup_battery", "none"]
    carded: bool = False
    shunted: bool = False
    # Optional AI self-state echoes (additive, issue 29/#46). Omitted or null means the game
    # could not observe it; never treat a missing field as unchanged state.
    floor_bolts: bool | None = None
    auto_announce_channel: str | None = None
    radio_frequency: float | None = None
    core_display: str | None = None


class CameraDestination(_Model):
    ref: Ref
    kind: Literal["camera", "area"]
    name: str
    area: str


class CameraDestinationsDelta(_Model):
    upsert: list[CameraDestination] = Field(default_factory=list)
    remove: list[Ref] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_refs(self) -> Self:
        upsert_refs = [destination.ref for destination in self.upsert]
        if len(upsert_refs) != len(set(upsert_refs)):
            raise ValueError("camera destination delta contains duplicate upserts")
        if len(self.remove) != len(set(self.remove)):
            raise ValueError("camera destination delta contains duplicate removals")
        if set(upsert_refs).intersection(self.remove):
            raise ValueError("camera destination delta cannot upsert and remove the same ref")
        return self


class Camera(_Model):
    area: str
    camera_ref: Ref | None = None
    x: int
    y: int
    z: int
    destinations: list[CameraDestination] | None = None
    destinations_delta: CameraDestinationsDelta | None = None
    destinations_truncated: bool = False

    @model_validator(mode="after")
    def validate_unique_destination_refs(self) -> Self:
        if self.destinations is not None:
            refs = [destination.ref for destination in self.destinations]
            if len(refs) != len(set(refs)):
                raise ValueError("camera destinations contain duplicate refs")
        return self


class Event(_Model):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"type": {"enum": ["radio", "speech"]}},
                        "required": ["type"],
                    },
                    "else": {"properties": {"event_id": {"type": "null"}}},
                },
                {
                    "if": {
                        "properties": {"type": {"const": "pda"}},
                        "required": ["type"],
                    },
                    "then": {"required": ["ref"], "properties": {"ref": {"type": "string"}}},
                },
                {
                    "if": {
                        "properties": {
                            "type": {"const": "alert"},
                            "alarm_state": {"enum": ["triggered", "cleared"]},
                        },
                        "required": ["type", "alarm_state"],
                    },
                    "then": {"required": ["alarm_type", "area"]},
                },
            ]
        },
    )
    type: Literal[
        "radio", "speech", "pda", "alert", "law_change", "action_result", "system",
        "holopad_call"
    ]
    time: float = Field(description="World time in seconds")
    source: str | None = Field(default=None, description="Speaker name; untrusted crew data")
    job: str | None = None
    channel: str | None = Field(default=None, description="Radio channel name when applicable")
    ref: Ref | None = Field(
        default=None,
        description="Opaque BYOND ref; for pda events, the authorized private-reply target",
    )
    speaker_ref: Ref | None = Field(
        default=None,
        description="Opaque BYOND mob ref for the observed crew speaker, when safely identifiable",
    )
    text: Text = ""
    event_id: EventId | None = Field(
        default=None,
        description="Opaque round-scoped identity for correlating retries/fanout of one speech event",
    )
    alarm_state: Literal["triggered", "cleared"] | None = None
    alarm_type: Literal["Atmosphere", "Fire", "Power", "Camera", "Burglar", "Motion"] | None = None
    area: str | None = Field(default=None, max_length=128)
    cameras: list[AlertCamera] | None = Field(default=None, max_length=MAX_ALERT_CAMERAS)

    @model_validator(mode="after")
    def validate_event_fields(self) -> Self:
        if self.type == "pda" and self.ref is None:
            raise ValueError("pda events require a reply target ref")
        if self.speaker_ref is not None and self.type not in {"radio", "speech", "pda"}:
            raise ValueError("speaker_ref is only valid for crew communication events")
        if self.type not in {"radio", "speech"} and self.event_id is not None:
            raise ValueError("event_id is only valid for crew speech or radio events")
        alarm_fields = (self.alarm_state, self.alarm_type, self.area, self.cameras)
        if self.type == "alert" and self.alarm_state is not None:
            if self.alarm_type is None or self.area is None:
                raise ValueError("structured alarm events require alarm_type and area")
        if self.type == "holopad_call":
            # holopad_call is a system event, not crew speech/radio/pda
            if self.event_id is not None:
                raise ValueError("event_id is not valid for holopad_call events")
            if self.speaker_ref is not None:
                raise ValueError("speaker_ref is not valid for holopad_call events")
        elif any(value is not None for value in alarm_fields):
            raise ValueError("alarm fields are only valid on structured alert events")
        return self


class ActionResult(_Model):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"examine_text": {"type": "string"}},
                        "required": ["examine_text"],
                    },
                    "then": {
                        "properties": {"type": {"const": "examine"}, "ok": {"const": True}}
                    },
                },
                {
                    "if": {
                        "properties": {"photo_summary": {"type": "string"}},
                        "required": ["photo_summary"],
                    },
                    "then": {
                        "properties": {"type": {"const": "take_picture"}, "ok": {"const": True}}
                    },
                },
                {
                    "if": {
                        "properties": {"alert_list": {"type": "object"}},
                        "required": ["alert_list"],
                    },
                    "then": {
                        "properties": {"type": {"const": "alert_list"}, "ok": {"const": True}}
                    },
                },
                {
                    "if": {
                        "properties": {"crew_monitor": {"type": "object"}},
                        "required": ["crew_monitor"],
                    },
                    "then": {
                        "properties": {"type": {"const": "crew_monitor"}, "ok": {"const": True}}
                    },
                },
                {
                    "if": {
                        "properties": {"security_records": {"type": "object"}},
                        "required": ["security_records"],
                    },
                    "then": {
                        "properties": {"type": {"const": "read_security_records"}, "ok": {"const": True}}
                    },
                },
                {
                    "if": {
                        "properties": {"medical_records": {"type": "object"}},
                        "required": ["medical_records"],
                    },
                    "then": {
                        "properties": {"type": {"const": "read_medical_records"}, "ok": {"const": True}}
                    },
                },
            ]
        },
    )
    action_index: int
    type: str
    ok: bool
    examine_text: ExamineText | None = Field(
        default=None, description="Untrusted text returned by a successful examine action"
    )
    photo_summary: PhotoSummary | None = Field(
        default=None, description="Bounded text summary of a successful take_picture capture"
    )
    crew_manifest: CrewManifestData | None = Field(
        default=None, description="Crew manifest UI data returned by a successful crew_manifest action"
    )
    crew_monitor: CrewMonitorData | None = Field(
        default=None,
        description="Suit-sensor crew monitor data returned by a successful crew_monitor action",
    )
    alert_list: AlertListData | None = Field(
        default=None,
        description="Current AI alert monitor data returned by a successful alert_list action",
    )
    security_records: SecurityRecordsData | None = Field(
        default=None,
        description="Security records data returned by a successful read_security_records action",
    )
    medical_records: MedicalRecordsData | None = Field(
        default=None,
        description="Medical records data returned by a successful read_medical_records action",
    )
    response_tick_id: int | None = Field(
        default=None,
        ge=1,
        description="Tick ID of the response whose actions[action_index] produced this result",
    )
    reason: (
        Literal[
            "unknown_type",
            "invalid_args",
            "invalid_channel",
            "invalid_ref",
            "not_visible",
            "dead",
            "cooldown",
            "rate_limited",
            "disabled",
            "network_unavailable",
            "not_available",
            "failed",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_examine_text(self) -> Self:
        if self.examine_text is not None and (self.type != "examine" or not self.ok):
            raise ValueError("examine_text is only valid for successful examine results")
        return self

    @model_validator(mode="after")
    def validate_photo_summary(self) -> Self:
        if self.photo_summary is not None and (self.type != "take_picture" or not self.ok):
            raise ValueError("photo_summary is only valid for successful take_picture results")
        return self

    @model_validator(mode="after")
    def validate_crew_manifest(self) -> Self:
        if self.crew_manifest is not None and (self.type != "crew_manifest" or not self.ok):
            raise ValueError("crew_manifest data is only valid for successful crew_manifest results")
        return self

    @model_validator(mode="after")
    def validate_crew_monitor(self) -> Self:
        if self.crew_monitor is not None and (self.type != "crew_monitor" or not self.ok):
            raise ValueError("crew_monitor data is only valid for successful crew_monitor results")
        return self

    @model_validator(mode="after")
    def validate_alert_list(self) -> Self:
        if self.alert_list is not None and (self.type != "alert_list" or not self.ok):
            raise ValueError("alert_list data is only valid for successful alert_list results")
        return self

    @model_validator(mode="after")
    def validate_security_records(self) -> Self:
        if self.security_records is not None and (
            self.type != "read_security_records" or not self.ok
        ):
            raise ValueError(
                "security_records data is only valid for successful read_security_records results"
            )
        return self

    @model_validator(mode="after")
    def validate_medical_records(self) -> Self:
        if self.medical_records is not None and (
            self.type != "read_medical_records" or not self.ok
        ):
            raise ValueError(
                "medical_records data is only valid for successful read_medical_records results"
            )
        return self


class CrewManifestData(_Model):
    """Crew names and displayed jobs from the in-game CrewManifest UI."""

    crew: list[dict[str, str]]


class CrewMonitorEntry(_Model):
    """One suit-sensor row; optional readings depend on the uniform's sensor mode."""

    ref: Ref
    name: str
    assignment: str | None = None
    sensor_broken: bool
    life_status: Literal["stable", "soft_crit", "hard_crit", "dead"] | None = None
    health: float | None = None
    oxydam: float | None = None
    toxdam: float | None = None
    burndam: float | None = None
    brutedam: float | None = None
    area: str | None = None
    z_pos: int | None = None
    x_pos: float | None = Field(default=None, ge=0, le=100)
    y_pos: float | None = Field(default=None, ge=0, le=100)


class CrewMonitorData(_Model):
    """Bounded crew-monitor rows from the current suit-sensor snapshot."""

    crew: list[CrewMonitorEntry] = Field(max_length=MAX_CREW_MONITOR_ENTRIES)


class SecurityRecordCrime(_Model):
    """One crime entry on a crew member's security record."""

    name: Text
    details: Text
    author: Text
    time: Text
    valid: bool


class SecurityRecordCitation(_Model):
    """One citation entry on a crew member's security record."""

    name: Text
    details: Text
    author: Text
    time: Text
    valid: bool
    fine: int = Field(ge=0)
    paid: bool


WantedStatus = Literal[
    "none",
    "suspected",
    "arrest",
    "incarcerated",
    "parole",
    "discharged",
]


class SecurityRecord(_Model):
    """One crew member's security record as exposed by a records console."""

    # Stable game-side reference for this exact record. Optional because older TG
    # builds do not emit it yet; when absent the record cannot be targeted by the
    # write actions.
    record_ref: Ref | None = Field(
        default=None,
        description="Stable game-side ref identifying this record; pass it back as "
                    "'record_ref' on a write action that targets this record. Absent "
                    "when the game server does not expose record refs, in which case "
                    "writes are unavailable.",
    )
    name: str
    age: int | None = None
    gender: str | None = None
    species: str | None = None
    rank: str | None = None
    trim: str | None = None
    blood_type: str | None = None
    dna_string: str | None = None
    fingerprint: str | None = None
    voice: str | None = None
    character_appearance: str | None = None
    wanted_status: WantedStatus | None = None
    security_note: Text | None = None
    crimes: list[SecurityRecordCrime] = Field(
        default_factory=list, max_length=MAX_RECORD_ITEMS
    )
    crimes_truncated: bool = False
    citations: list[SecurityRecordCitation] = Field(
        default_factory=list, max_length=MAX_RECORD_ITEMS
    )
    citations_truncated: bool = False


class SecurityRecordsData(_Model):
    """Bounded security-records rows from a successful read_security_records result."""

    truncated: bool = False
    records: list[SecurityRecord] = Field(
        default_factory=list, max_length=MAX_RECORDS
    )


class MedicalNote(_Model):
    """One medical note entry on a crew member's medical record."""

    author: Text
    content: Text
    time: Text


class MedicalRecord(_Model):
    """One crew member's medical record as exposed by a records console."""

    # Same optional ref plumbing as SecurityRecord; see there.
    record_ref: Ref | None = Field(
        default=None,
        description="Stable game-side ref identifying this record; pass it back as "
                    "'record_ref' on a write action that targets this record. Absent "
                    "when the game server does not expose record refs, in which case "
                    "writes are unavailable.",
    )
    name: str
    age: int | None = None
    gender: str | None = None
    species: str | None = None
    rank: str | None = None
    trim: str | None = None
    blood_type: str | None = None
    dna_string: str | None = None
    fingerprint: str | None = None
    voice: str | None = None
    character_appearance: str | None = None
    physical_status: Text | None = None
    mental_status: Text | None = None
    cause_of_death: Text | None = None
    medical_notes: list[MedicalNote] = Field(
        default_factory=list, max_length=MAX_RECORD_ITEMS
    )
    notes_truncated: bool = False
    major_disabilities: Text | None = None
    major_disabilities_desc: Text | None = None
    minor_disabilities: Text | None = None
    minor_disabilities_desc: Text | None = None
    quirk_notes: Text | None = None


class MedicalRecordsData(_Model):
    """Bounded medical-records rows from a successful read_medical_records result."""

    truncated: bool = False
    records: list[MedicalRecord] = Field(
        default_factory=list, max_length=MAX_RECORDS
    )


class AlertCamera(_Model):
    """Camera linked to an active alert; refs are current observation handles."""

    ref: Ref
    name: str = Field(max_length=128)


class AlertEntry(_Model):
    area: str = Field(max_length=128)
    sources: int = Field(ge=1)
    cameras: list[AlertCamera] = Field(max_length=MAX_ALERT_CAMERAS)


class AlertCategory(_Model):
    name: Literal["Atmosphere", "Fire", "Power", "Camera", "Burglar", "Motion"]
    alerts: list[AlertEntry]


class AlertListData(_Model):
    """Current AI station alert list, including linked cameras for active areas."""

    alarms: list[AlertCategory] = Field(max_length=6)
    truncated: bool = False

    @model_validator(mode="after")
    def validate_alert_count(self) -> Self:
        if sum(len(category.alerts) for category in self.alarms) > MAX_ALERTS:
            raise ValueError(f"alert list exceeds {MAX_ALERTS} active areas")
        names = [category.name for category in self.alarms]
        if len(names) != len(set(names)):
            raise ValueError("alert list contains duplicate categories")
        return self


class Entity(_Model):
    ref: Ref
    kind: Literal[
        "crew",
        "airlock",
        "alarm",
        "fire_alarm",
        "apc",
        "other",
        "communications",
        "records_console",
        "holopad",
    ]
    name: str
    job: str | None = None
    x: int
    y: int
    state: list[str] = Field(
        default_factory=list,
        description="e.g. open, closed, bolted, electrified, fire, atmos, power, dead, crit; "
                    "airlocks may additionally report welded, emergency_access, no_power, "
                    "ai_control_disabled, ai_control_hacked and hacking_in_progress; entities "
                    "with kind 'fire_alarm' report the existing 'fire' tag plus additive "
                    "no_power and auto_detect_off",
    )
    health: float | None = Field(
        default=None,
        ge=0,
        le=100,
        description="Medical HUD health reading (0-100); null when sensors are off or unavailable.",
    )
    life_status: Literal["stable", "soft_crit", "hard_crit", "dead"] | None = Field(
        default=None,
        description="Medical HUD life status; null when sensors are off or unavailable.",
    )
    sensors_on: bool | None = Field(
        default=None,
        description="Whether the AI's sensor overlay is currently active. When true, health and "
                    "life_status may be populated for visible crew members.",
    )


class Snapshot(_Model):
    entities: list[Entity] = Field(default_factory=list, max_length=MAX_ENTITIES)
    truncated: bool = False


class StoredPhoto(_Model):
    ref: Ref = Field(description="Opaque photo reference (e.g. [photo_1]); use it as pda_message.photo_ref")
    name: Text = Field(description="Human-readable photo label supplied by the game")


class PersonalityPreset(_Model):
    id: PersonalityPresetId
    tone: Tone
    formality: Formality
    verbosity: Verbosity
    humor: Humor
    quirk: Quirk


class ShuttleState(_Model):
    mode: Literal[
        "idle",
        "igniting",
        "recalled",
        "called",
        "docked",
        "stranded",
        "disabled",
        "escape",
        "endgame: game over",
        "recharging",
        "landing",
    ]
    time_left_ds: int | None = Field(
        default=None,
        description="Deciseconds remaining on the shuttle timer when mode is 'called'; null otherwise",
    )
    can_call: bool = Field(description="Whether SSshuttle.canEvac() permits a call right now")
    call_block_reason: str | None = Field(
        default=None,
        max_length=256,
        description="Game-supplied reason a shuttle call is blocked, when can_call is false",
    )


class StationState(_Model):
    shuttle: ShuttleState | None = None
    alert_level: Literal["green", "blue", "red", "delta"] | None = Field(
        default=None,
        description="Current station security level, as reported by the game",
    )
    emergency_access: bool | None = Field(
        default=None,
        description="Whether emergency maintenance access is currently enabled station-wide",
    )


class TickRequest(_Model):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = PROTOCOL_VERSION
    tick_id: int = Field(ge=1, description="Monotonic per round; echoed in the response")
    round_id: str | None = None
    station_name: str | None = Field(default=None, max_length=MAX_STATION_NAME)
    personality_presets: list[PersonalityPreset] | None = Field(
        default=None, max_length=MAX_PERSONALITY_PRESETS
    )
    laws: list[Law]
    status: Status
    camera: Camera
    radio_channels: list[RadioChannel] | None = Field(
        default=None, max_length=MAX_RADIO_CHANNELS,
        description="Radio channels the game currently accepts for say_radio, exactly as "
                    "TG's acceptance check compares them; null when unreported (#252)",
    )
    photos: list[StoredPhoto] | None = Field(
        default=None,
        max_length=MAX_STORED_PHOTOS,
        description="Photos stored on the AI's silicon camera, newest-cap applied by the game; "
                    "null when none are attached",
    )
    events: list[Event] = Field(default_factory=list, max_length=MAX_EVENTS)
    dropped_events: int = Field(default=0, ge=0)
    action_results: list[ActionResult] = Field(
        default_factory=list, description="Outcomes of the previous response's actions"
    )
    snapshot: Snapshot | None = None
    station: StationState | None = Field(
        default=None,
        description="Station state (shuttle, alert level, emergency access); null when the "
                    "game cannot serialise it",
    )

    @model_validator(mode="after")
    def validate_tick(self) -> Self:
        if self.personality_presets is not None:
            preset_ids = [preset.id for preset in self.personality_presets]
            if len(preset_ids) != len(set(preset_ids)):
                raise ValueError("personality preset IDs must be unique")
        if self.photos is not None:
            photo_refs = [photo.ref for photo in self.photos]
            if len(photo_refs) != len(set(photo_refs)):
                raise ValueError("stored photo refs must be unique")
        return self


# ---- agent -> DM (response to /tick) ----


class SayRadio(_Model):
    type: Literal["say_radio"]
    # Bounded like the other display options (#252): the game, not the model, owns the
    # accepted channel names, and an unbounded echo of a fabricated one is prompt-injection bait.
    channel: DisplayOption
    message: Text


class AiAnnouncement(_Model):
    type: Literal["ai_announcement"]
    message: Text


class StateLaws(_Model):
    type: Literal["state_laws"]


class CrewManifest(_Model):
    type: Literal["crew_manifest"]


class CrewMonitor(_Model):
    type: Literal["crew_monitor"]


class AlertList(_Model):
    type: Literal["alert_list"]


class PdaMessage(_Model):
    type: Literal["pda_message"]
    target_ref: Ref
    message: Text
    photo_ref: Ref | None = Field(
        default=None,
        description="Ref from the latest photos list; the game validates it and rejects unknown "
                    "refs. Never guess or reuse stale photo refs.",
    )


class JumpToCamera(_Model):
    type: Literal["jump_to_camera"]
    target_ref: Ref = Field(description="Camera or area ref from current camera.destinations")


class TrackMob(_Model):
    type: Literal["track_mob"]
    mob_ref: Ref = Field(
        description="Living character ref from the latest snapshot or crew monitor result"
    )


class Examine(_Model):
    type: Literal["examine"]
    target_ref: Ref = Field(description="Entity ref from the latest snapshot.entities")


class TakePicture(_Model):
    type: Literal["take_picture"]
    target_ref: Ref = Field(description="Entity ref from the latest snapshot.entities")


class ToggleDoorOpen(_Model):
    type: Literal["toggle_door_open"]
    door_ref: Ref


class ToggleDoorBolt(_Model):
    type: Literal["toggle_door_bolt"]
    door_ref: Ref


class SetDoorElectrified(_Model):
    type: Literal["set_door_electrified"]
    door_ref: Ref
    state: bool


class ToggleDoorEmergencyAccess(_Model):
    type: Literal["toggle_door_emergency_access"]
    door_ref: Ref = Field(
        description="Airlock ref from the latest snapshot.entities with kind 'airlock'. This is "
                    "the per-door emergency access override, not the station-wide "
                    "toggle_emergency_access console action"
    )


class HackAirlockControl(_Model):
    type: Literal["hack_airlock_control"]
    door_ref: Ref = Field(
        description="Airlock ref from the latest snapshot.entities with kind 'airlock' whose state "
                    "includes 'ai_control_disabled'; only doors that permit hacking accept this"
    )


class TriggerFireAlarm(_Model):
    type: Literal["trigger_fire_alarm"]
    device_ref: Ref = Field(
        description="Fire alarm ref from the latest snapshot.entities with kind "
                    "'fire_alarm'"
    )


class ResetFireAlarm(_Model):
    type: Literal["reset_fire_alarm"]
    device_ref: Ref = Field(
        description="Fire alarm ref from the latest snapshot.entities with kind "
                    "'fire_alarm' whose state includes 'fire'"
    )


class SetFireAlarmAutoDetect(_Model):
    type: Literal["set_fire_alarm_auto_detect"]
    device_ref: Ref = Field(
        description="Fire alarm ref from the latest snapshot.entities with kind "
                    "'fire_alarm'; any panel controls detection for its whole area"
    )
    state: bool = Field(
        description="true enables automatic fire detection for the device's entire area, "
                    "false disables it"
    )


class ToggleCameraLight(_Model):
    type: Literal["toggle_camera_light"]


class ToggleSensors(_Model):
    type: Literal["toggle_sensors"]


class CallEmergencyShuttle(_Model):
    type: Literal["call_emergency_shuttle"]
    reason: Text = Field(
        description="Nature of the emergency; at least 12 trimmed characters are "
                    "required by the game, regardless of alert level"
    )


class SetSecurityLevel(_Model):
    type: Literal["set_security_level"]
    console_ref: Ref = Field(
        description="Communications console ref from the latest snapshot.entities with "
                    "kind 'communications'"
    )
    level: Literal["green", "blue"] = Field(
        description="Only green and blue are permitted for silicon users; the game "
                    "rejects red/delta and doomsday-locked levels"
    )


class ToggleEmergencyAccess(_Model):
    type: Literal["toggle_emergency_access"]
    console_ref: Ref = Field(
        description="Communications console ref from the latest snapshot.entities with "
                    "kind 'communications'"
    )


class SetStatusMessage(_Model):
    type: Literal["set_status_message"]
    console_ref: Ref = Field(
        description="Communications console ref from the latest snapshot.entities with "
                    "kind 'communications'"
    )
    upper_text: StatusLine
    lower_text: StatusLine


class SetStatusPicture(_Model):
    type: Literal["set_status_picture"]
    console_ref: Ref = Field(
        description="Communications console ref from the latest snapshot.entities with "
                    "kind 'communications'"
    )
    picture: str = Field(
        description="Status display picture name approved by the game (for example "
                    "'blank', 'shuttle', 'biohazard', 'currentalert'); unknown names are rejected"
    )


class ReadSecurityRecords(_Model):
    type: Literal["read_security_records"]
    console_ref: Ref = Field(
        description="Security records console ref from the latest snapshot.entities with "
                    "kind 'records_console'"
    )


class ReadMedicalRecords(_Model):
    type: Literal["read_medical_records"]
    console_ref: Ref = Field(
        description="Medical records console ref from the latest snapshot.entities with "
                    "kind 'records_console'"
    )


class SetWantedStatus(_Model):
    type: Literal["set_wanted_status"]
    console_ref: Ref = Field(
        description="Ref of a security records console from the latest snapshot.entities "
                    "(kind 'records_console', state includes 'security')"
    )
    record_ref: Ref = Field(
        description="The 'record_ref' of a crew member from a recent successful "
                    "read_security_records result; refs from older reads may no longer "
                    "resolve and are rejected game-side"
    )
    status: WantedStatus = Field(
        description="New wanted status for the record. The game rejects 'arrest' unless "
                    "the record has at least one crime on file"
    )


class SetSecurityNote(_Model):
    type: Literal["set_security_note"]
    console_ref: Ref = Field(
        description="Ref of a security records console from the latest snapshot.entities "
                    "(kind 'records_console', state includes 'security')"
    )
    record_ref: Ref = Field(
        description="The 'record_ref' of a crew member from a recent successful "
                    "read_security_records result; refs from older reads may no longer "
                    "resolve and are rejected game-side"
    )
    note: Text = Field(
        description="Replacement security note text, at most 500 characters. The game "
                    "sanitizes and truncates the stored value; an empty or unusable note "
                    "clears the record's existing security note"
    )


class ToggleFloorBolts(_Model):
    type: Literal["toggle_floor_bolts"]


class SetAutoAnnounceChannel(_Model):
    type: Literal["set_auto_announce_channel"]
    channel: DisplayOption = Field(
        description="Exact game radio channel for automated announcements: 'Default', "
                    "'None', or a department/channel name from the AI radio console"
    )


class SetCoreDisplay(_Model):
    type: Literal["set_core_display"]
    option: DisplayOption = Field(
        description="Exact name of a game-owned AI core display screen, one of: :thinking:, "
                    "Alien, Angel, Banned, Bliss, Blue, Clown, Database, Dorf, Firewall, Fuzzy, "
                    "Gentoo, Glitchman, Gondola, Goon, Hades, HAL 9000, Heartline, Helios, House, "
                    "Inverted, Matrix, Monochrome, Murica, Nanotrasen, Not Malf, Portrait, "
                    "President, Rainbow, Random, Red October, Red, Static, Syndicat Meow, Text, "
                    "Too Deep, Triumvirate-M, Triumvirate, Weird. Pick one fitting your current "
                    "personality profile; flavor only"
    )


class SetAiStatusDisplay(_Model):
    type: Literal["set_ai_status_display"]
    option: DisplayOption = Field(
        description="Exact name of a game-owned station status display emotion, one of: Awesome, "
                    "Blank, Blue Glow, Confused, Dead, Dorfy, Download, Facepalm, Friend Computer, "
                    "Happy, Neutral, Problems?, Red Glow, Sad, Thinking, Unsure, Very Happy. Pick "
                    "the single option matching your current mood and personality"
    )


class AddMedicalNote(_Model):
    type: Literal["add_medical_note"]
    console_ref: Ref = Field(
        description="Ref of a medical records console from the latest snapshot.entities "
                    "(kind 'records_console', state includes 'medical')"
    )
    record_ref: Ref = Field(
        description="The 'record_ref' of a crew member from a recent successful "
                    "read_medical_records result; refs from older reads may no longer "
                    "resolve and are rejected game-side"
    )
    note: Text = Field(
        description="New medical note content, at most 500 characters. The game applies "
                    "strict name-style sanitization and rejects unusable text; each "
                    "record keeps only its three most recent notes"
    )



class CallHolopad(_Model):
    type: Literal["call_holopad"]
    target_ref: Ref = Field(
        description="Ref of a holopad entity from the latest snapshot.entities with "
                    "kind 'holopad'; only pads that are currently active and reachable accept calls"
    )


class HangupHolopad(_Model):
    type: Literal["hangup_holopad"]
    target_ref: Ref = Field(
        description="Ref of a holopad entity from the latest snapshot.entities with "
                    "kind 'holopad' that is currently in use; hangup terminates the active call"
    )


class ProjectOnHolopad(_Model):
    type: Literal["project_on_holopad"]
    target_ref: Ref = Field(
        description="Ref of a holopad entity from the latest snapshot.entities with "
                    "kind 'holopad' that is not already projecting; activates its projection display"
    )


class ProjectOffHolopad(_Model):
    type: Literal["project_off_holopad"]
    target_ref: Ref = Field(
        description="Ref of a holopad entity from the latest snapshot.entities with "
                    "kind 'holopad' that is currently projecting; deactivates its projection display"
    )


Action = Annotated[
    SayRadio
    | AiAnnouncement
    | StateLaws
    | CrewManifest
    | CrewMonitor
    | AlertList
    | PdaMessage
    | JumpToCamera
    | TrackMob
    | Examine
    | TakePicture
    | ToggleDoorOpen
    | ToggleDoorBolt
    | SetDoorElectrified
    | ToggleDoorEmergencyAccess
    | HackAirlockControl
    | TriggerFireAlarm
    | ResetFireAlarm
    | SetFireAlarmAutoDetect
    | ToggleCameraLight
    | ToggleSensors
    | CallEmergencyShuttle
    | SetSecurityLevel
    | ToggleEmergencyAccess
    | SetStatusMessage
    | SetStatusPicture
    | ReadSecurityRecords
    | ReadMedicalRecords
    | SetWantedStatus
    | SetSecurityNote
    | AddMedicalNote
    | ToggleFloorBolts
    | SetAutoAnnounceChannel
    | SetCoreDisplay
    | SetAiStatusDisplay
    | CallHolopad
    | HangupHolopad
    | ProjectOnHolopad
    | ProjectOffHolopad,
    Field(discriminator="type"),
]


class TickError(_Model):
    """Why an accepted tick produced no generated actions (#223).

    Present only on degraded generations; its absence (or a successful
    response) means the agent simply had nothing to say. Observability only:
    DM dispatch and retry behavior must not depend on it.
    """

    kind: Literal[
        "context_budget_exceeded",
        "generation_deadline",
        "paced_skip",
        "provider_timeout",
        "provider_error",
    ]


class TickResponse(_Model):
    version: Literal[1] = PROTOCOL_VERSION
    tick_id: int
    actions: list[Action] = Field(default_factory=list, max_length=MAX_ACTIONS)
    error: TickError | None = None


class ResetRequest(_Model):
    version: Literal[1] = PROTOCOL_VERSION
    round_id: str | None = None


class ResetResponse(_Model):
    ok: bool = True
