"""DM <-> agent wire protocol, version 1. Keep docs/protocol.md in sync."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

PROTOCOL_VERSION = 1
MAX_EVENTS = 50
MAX_ENTITIES = 60
MAX_ACTIONS = 3
MAX_TEXT = 500
MAX_STATION_NAME = 80
MAX_PAYLOAD_BYTES = 64 * 1024

Text = Annotated[str, Field(max_length=MAX_TEXT)]
Ref = Annotated[str, Field(min_length=1, max_length=64)]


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


class Camera(_Model):
    area: str
    camera_ref: Ref | None = None
    x: int
    y: int
    z: int


class Event(_Model):
    type: Literal["radio", "speech", "alert", "law_change", "action_result", "system"]
    time: float = Field(description="World time in seconds")
    source: str | None = Field(default=None, description="Speaker name; untrusted crew data")
    job: str | None = None
    channel: str | None = Field(default=None, description="Radio channel name when applicable")
    ref: Ref | None = None
    text: Text = ""


class ActionResult(_Model):
    action_index: int
    type: str
    ok: bool
    reason: (
        Literal[
            "unknown_type",
            "invalid_args",
            "invalid_ref",
            "not_visible",
            "dead",
            "cooldown",
            "rate_limited",
            "disabled",
            "failed",
        ]
        | None
    ) = None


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


class TickRequest(_Model):
    version: Literal[1] = PROTOCOL_VERSION
    tick_id: int = Field(ge=1, description="Monotonic per round; echoed in the response")
    round_id: str | None = None
    station_name: str | None = Field(default=None, max_length=MAX_STATION_NAME)
    laws: list[Law]
    status: Status
    camera: Camera
    events: list[Event] = Field(default_factory=list, max_length=MAX_EVENTS)
    dropped_events: int = Field(default=0, ge=0)
    action_results: list[ActionResult] = Field(
        default_factory=list, description="Outcomes of the previous response's actions"
    )
    snapshot: Snapshot | None = None


# ---- agent -> DM (response to /tick) ----


class SayRadio(_Model):
    type: Literal["say_radio"]
    channel: str
    message: Text


class AiAnnouncement(_Model):
    type: Literal["ai_announcement"]
    message: Text


class PdaMessage(_Model):
    type: Literal["pda_message"]
    target_ref: Ref
    message: Text


class JumpToCamera(_Model):
    type: Literal["jump_to_camera"]
    target_ref: Ref = Field(description="Camera or area ref")


class TrackMob(_Model):
    type: Literal["track_mob"]
    mob_ref: Ref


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
    | PdaMessage
    | JumpToCamera
    | TrackMob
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
