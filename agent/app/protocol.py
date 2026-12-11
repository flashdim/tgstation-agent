"""DM <-> agent wire protocol, version 1. Keep docs/protocol.md in sync."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROTOCOL_VERSION = 1
MAX_EVENTS = 50
MAX_ENTITIES = 60
MAX_ACTIONS = 3
MAX_TEXT = 500
MAX_EXAMINE_TEXT = 2_000
MAX_STATION_NAME = 80
MAX_ARRIVAL_ID = 64
MAX_ARRIVAL_LABEL = 80
MAX_EVENT_ID = 64
MAX_PERSONALITY_PRESETS = 16
MAX_PERSONALITY_PRESET_ID = 32
MAX_PAYLOAD_BYTES = 64 * 1024

Text = Annotated[str, Field(max_length=MAX_TEXT)]
ExamineText = Annotated[str, Field(max_length=MAX_EXAMINE_TEXT)]
Ref = Annotated[str, Field(min_length=1, max_length=64)]
ArrivalId = Annotated[
    str, Field(min_length=1, max_length=MAX_ARRIVAL_ID, pattern=r"^[A-Za-z0-9_-]+$")
]
ArrivalLabel = Annotated[
    str, Field(min_length=1, max_length=MAX_ARRIVAL_LABEL, pattern=r"\S")
]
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
    "calm", "warm", "measured", "curious", "upbeat", "steady", "thoughtful", "wry"
]
Formality = Literal["formal", "casual", "neutral"]
Verbosity = Literal["concise", "balanced"]
Humor = Literal["none", "light", "dry"]
Quirk = Literal[
    "plain-spoken",
    "encouraging",
    "observant",
    "inquisitive",
    "supportive",
    "practical",
    "reflective",
    "understated",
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
                        "properties": {"type": {"const": "human_arrival"}},
                        "required": ["type"],
                    },
                    "then": {
                        "required": ["arrival_id", "arrival_kind"],
                        "properties": {
                            "arrival_id": {"type": "string"},
                            "arrival_kind": {"type": "string"},
                            "source": {"type": "null"},
                            "job": {"type": "null"},
                            "channel": {"type": "null"},
                            "ref": {"type": "null"},
                            "text": {"const": ""},
                        },
                    },
                    "else": {
                        "properties": {
                            "arrival_id": {"type": "null"},
                            "arrival_kind": {"type": "null"},
                            "arrival_name": {"type": "null"},
                            "arrival_job": {"type": "null"},
                        }
                    },
                },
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
            ]
        },
    )
    type: Literal[
        "radio", "speech", "pda", "alert", "law_change", "action_result", "system", "human_arrival"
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
    arrival_id: ArrivalId | None = Field(
        default=None,
        description="Opaque, round-scoped identity for deduplicating delivery of an arrival event",
    )
    arrival_kind: Literal["round_start", "late_join"] | None = None
    arrival_name: ArrivalLabel | None = Field(
        default=None, description="AI-visible display name; untrusted player-controlled data"
    )
    arrival_job: ArrivalLabel | None = Field(
        default=None, description="AI-visible job label; untrusted observation data"
    )

    @model_validator(mode="after")
    def validate_arrival_fields(self) -> Self:
        arrival_fields = (self.arrival_id, self.arrival_kind, self.arrival_name, self.arrival_job)
        if self.type == "human_arrival":
            if self.arrival_id is None or self.arrival_kind is None:
                raise ValueError("human_arrival requires arrival_id and arrival_kind")
            if any(value is not None for value in (
                self.source, self.job, self.channel, self.ref, self.speaker_ref
            )):
                raise ValueError("human_arrival must use arrival-specific identity fields")
            if self.text:
                raise ValueError("human_arrival cannot include generic event text")
            if any(
                value is not None and not value.strip()
                for value in (self.arrival_name, self.arrival_job)
            ):
                raise ValueError("arrival labels must not be blank")
        elif any(value is not None for value in arrival_fields):
            raise ValueError("arrival-specific fields are only valid for human_arrival")
        if self.type == "pda" and self.ref is None:
            raise ValueError("pda events require a reply target ref")
        if self.speaker_ref is not None and self.type not in {"radio", "speech", "pda"}:
            raise ValueError("speaker_ref is only valid for crew communication events")
        if self.type not in {"radio", "speech"} and self.event_id is not None:
            raise ValueError("event_id is only valid for crew speech or radio events")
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
                }
            ]
        },
    )
    action_index: int
    type: str
    ok: bool
    examine_text: ExamineText | None = Field(
        default=None, description="Untrusted text returned by a successful examine action"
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
            "failed",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_examine_text(self) -> Self:
        if self.examine_text is not None and (self.type != "examine" or not self.ok):
            raise ValueError("examine_text is only valid for successful examine results")
        return self


class Entity(_Model):
    ref: Ref
    kind: Literal["crew", "airlock", "alarm", "apc", "other"]
    name: str
    job: str | None = None
    x: int
    y: int
    state: list[str] = Field(
        default_factory=list,
        description="e.g. open, closed, bolted, electrified, fire, atmos, power, dead, crit",
    )


class Snapshot(_Model):
    entities: list[Entity] = Field(default_factory=list, max_length=MAX_ENTITIES)
    truncated: bool = False


class ArrivalContact(_Model):
    arrival_id: ArrivalId
    target_ref: Ref
    duties: Text | None = None
    destination: ArrivalLabel | None = None
    route: Text | None = None


class PersonalityPreset(_Model):
    id: PersonalityPresetId
    tone: Tone
    formality: Formality
    verbosity: Verbosity
    humor: Humor
    quirk: Quirk


class TickRequest(_Model):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "anyOf": [
                            {
                                "properties": {
                                    "events": {
                                        "contains": {
                                            "properties": {"type": {"const": "human_arrival"}},
                                            "required": ["type"],
                                        }
                                    }
                                },
                                "required": ["events"],
                            },
                            {
                                "properties": {"arrival_contacts": {"minItems": 1}},
                                "required": ["arrival_contacts"],
                            },
                        ]
                    },
                    "then": {
                        "required": ["round_id"],
                        "properties": {
                            "round_id": {"type": "string", "minLength": 1, "pattern": r"\S"}
                        },
                    },
                }
            ]
        },
    )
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
    events: list[Event] = Field(default_factory=list, max_length=MAX_EVENTS)
    dropped_events: int = Field(default=0, ge=0)
    action_results: list[ActionResult] = Field(
        default_factory=list, description="Outcomes of the previous response's actions"
    )
    arrival_contacts: list[ArrivalContact] = Field(default_factory=list, max_length=MAX_EVENTS)
    snapshot: Snapshot | None = None

    @model_validator(mode="after")
    def validate_arrival_round(self) -> Self:
        if (self.arrival_contacts or any(event.type == "human_arrival" for event in self.events)) and (
            self.round_id is None or not self.round_id.strip()
        ):
            raise ValueError("round_id is required for human_arrival or arrival_contacts")
        if self.personality_presets is not None:
            preset_ids = [preset.id for preset in self.personality_presets]
            if len(preset_ids) != len(set(preset_ids)):
                raise ValueError("personality preset IDs must be unique")
        return self


# ---- agent -> DM (response to /tick) ----


class SayRadio(_Model):
    type: Literal["say_radio"]
    channel: str
    message: Text


class AiAnnouncement(_Model):
    type: Literal["ai_announcement"]
    message: Text


class StateLaws(_Model):
    type: Literal["state_laws"]


class PdaMessage(_Model):
    type: Literal["pda_message"]
    target_ref: Ref
    message: Text


class JumpToCamera(_Model):
    type: Literal["jump_to_camera"]
    target_ref: Ref = Field(description="Camera or area ref from current camera.destinations")


class TrackMob(_Model):
    type: Literal["track_mob"]
    mob_ref: Ref = Field(description="Living character ref from the latest perception snapshot")


class Examine(_Model):
    type: Literal["examine"]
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


Action = Annotated[
    SayRadio
    | AiAnnouncement
    | StateLaws
    | PdaMessage
    | JumpToCamera
    | TrackMob
    | Examine
    | ToggleDoorOpen
    | ToggleDoorBolt
    | SetDoorElectrified,
    Field(discriminator="type"),
]


class TickResponse(_Model):
    version: Literal[1] = PROTOCOL_VERSION
    tick_id: int
    actions: list[Action] = Field(default_factory=list, max_length=MAX_ACTIONS)


class ResetRequest(_Model):
    version: Literal[1] = PROTOCOL_VERSION
    round_id: str | None = None


class ResetResponse(_Model):
    ok: bool = True
