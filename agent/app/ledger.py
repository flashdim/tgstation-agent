"""Bounded per-round record of dispatches, not claims about what they answered."""

import hashlib
import html
import logging
import re
from collections import deque
from dataclasses import dataclass

from app import diagnostics
from app.protocol import Action, Event, TickRequest

logger = logging.getLogger(__name__)

MAX_RESPONSES = 16
GUARD_WINDOW = 8
LAW_REQUEST = re.compile(
    r"\b(?:state|list|show|tell|recite|read|give|repeat|share|announce|report|say|"
    r"remind|provide|display|describe|broadcast|hear|enumerate)\b"
    r".*\b(?:laws?|lawset)\b"
    r"|\b(?:what|which)\b.*\b(?:laws?|lawset)\b"
    r"|\b(?:laws?|lawset)\b.*\b(?:please|again|state|list|recite|read|repeat)\b"
    r"|\b(?:repeat|say|state|read)\s+(?:them|those|that)\s+again\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def is_state_laws_request(
    tick: TickRequest, additional_events: list[Event] | None = None
) -> bool:
    exclusion = (
        r"\b(?:not|never|don't|do not|didn't|did not|stop|avoid|refrain|"
        r"why|how often|what makes)\b"
    )
    events = [*tick.events, *(additional_events or [])]
    return any(
        event.type in {"radio", "speech", "pda"}
        and (event.source or "").strip().casefold()
        not in {"automated announcement system", "the automated announcement system"}
        and any(
            not re.search(exclusion, sentence)
            and LAW_REQUEST.search(normalize(sentence))
            for sentence in re.split(r"[.!?;]+", event.text.casefold())
        )
        for event in events
    )


@dataclass
class Dispatch:
    action: Action
    result: str = "unknown"
    normalized_text: str | None = None


@dataclass
class Response:
    tick_id: int
    sequence: int
    epoch: int
    dispatches: list[Dispatch]
    observations: list[dict[str, str | None]]


class ResponseLedger:
    def __init__(self) -> None:
        self.responses: deque[Response] = deque(maxlen=MAX_RESPONSES)
        self.sequence = 0
        self.epoch = 0
        self.conditions: str | None = None
        self.laws: str | None = None
        self.last_tick: int | None = None
        self.correlation_unsafe = False
        self.last_state_laws: Dispatch | None = None
        self.followup_pending = False
        self.jump_verification_pending = False
        self.tick_has_evidence = False

    def begin(self, tick: TickRequest) -> None:
        conditions = tick.model_dump_json(
            include={"laws", "status", "camera", "snapshot", "station_name"}
        )
        laws = tick.model_dump_json(include={"laws"})
        if self.last_tick is not None and tick.tick_id <= self.last_tick:
            self.correlation_unsafe = True
        changed_context = (
            self.conditions != conditions
            or tick.dropped_events
            or (self.last_tick is not None and tick.tick_id <= self.last_tick)
        )
        self.tick_has_evidence = bool(
            (changed_context and self.last_tick is not None) or tick.events or tick.dropped_events
        )
        if self.jump_verification_pending:
            self.followup_pending = True
            self.jump_verification_pending = False
        elif self.tick_has_evidence or self.last_tick is None:
            self.followup_pending = True
        if changed_context or tick.events:
            self.epoch += 1
        if (
            self.laws != laws
            or tick.dropped_events
            or (self.last_tick is not None and tick.tick_id <= self.last_tick)
            or any(event.type == "law_change" for event in tick.events)
            or is_state_laws_request(tick)
        ):
            self.last_state_laws = None
        self.conditions = conditions
        self.laws = laws
        self.last_tick = tick.tick_id
        self.sequence += 1

        # A legacy result is safe only when this index/type identifies exactly one
        # retained response, and it is the immediately preceding response.
        if self.correlation_unsafe:
            return
        for result in tick.action_results:
            if (
                result.response_tick_id is not None
                and sum(response.tick_id == result.response_tick_id for response in self.responses)
                != 1
            ):
                continue
            matches = [
                (response, response.dispatches[result.action_index])
                for response in self.responses
                if 0 <= result.action_index < len(response.dispatches)
                and response.dispatches[result.action_index].action.type == result.type
                and (result.response_tick_id is None or response.tick_id == result.response_tick_id)
            ]
            if len(matches) != 1:
                continue
            response, dispatch = matches[0]
            if result.response_tick_id is None and response.sequence != self.sequence - 1:
                continue
            new_result = "ok" if result.ok else "failed"
            previous_result = dispatch.result
            if dispatch.result == "unknown":
                dispatch.result = new_result
            elif dispatch.result != new_result:
                dispatch.result = "conflicting"
            if dispatch.result != previous_result and (
                dispatch.result != "ok"
                or dispatch.action.type
                not in {"say_radio", "ai_announcement", "pda_message", "state_laws"}
            ):
                self.tick_has_evidence = True
                self.followup_pending = True

    def filter_unchanged_actions(self, actions: list[Action], enabled: bool) -> list[Action]:
        if enabled and not self.followup_pending and actions:
            logger.warning("Suppressed actions on unchanged tick")
            diagnostics.summary(
                "unchanged_tick.suppressed", result="unchanged", action_count=len(actions)
            )
            return []
        return actions

    def finish_tick(self, actions: list[Action]) -> None:
        # An unanswered observation gets one later successful generation to respond.
        self.followup_pending = self.tick_has_evidence and not actions

    def record_jump_dispatch(self, retained_observations: bool = False) -> None:
        if self.tick_has_evidence or retained_observations or self.sequence == 1:
            self.jump_verification_pending = True

    def summary(self) -> list[dict]:
        entries = []
        for response in self.responses:
            for index, dispatch in enumerate(response.dispatches):
                action = dispatch.action
                if action.type not in {"say_radio", "ai_announcement", "pda_message"}:
                    continue
                entries.append(
                    {
                        "tick_id": response.tick_id,
                        "action_index": index,
                        "channel": html.escape(
                            action.channel
                            if action.type == "say_radio"
                            else (
                                f"pda:{action.target_ref}"
                                if action.type == "pda_message"
                                else "announcement"
                            ),
                            quote=True,
                        ),
                        "text": html.escape(action.message, quote=True),
                        "dispatch": dispatch.result,
                        "observations_present_not_attribution": response.observations,
                    }
                )
        return entries[-8:]

    def filter_actions(
        self,
        tick: TickRequest,
        actions: list[Action],
        enabled: bool,
        additional_events: list[Event] | None = None,
    ) -> list[Action]:
        state_laws_authorized = (
            tick.tick_id == 10 or is_state_laws_request(tick, additional_events)
        )
        if state_laws_authorized:
            self.last_state_laws = None
        kept = []
        radio_channels: set[str] = set()
        for action in actions:
            if action.type == "state_laws" and not state_laws_authorized:
                logger.warning("Suppressed unsolicited state_laws action")
                diagnostics.summary("state_laws.suppressed", result="not_commanded")
                continue
            if (
                enabled
                and action.type == "state_laws"
                and (
                    any(kept_action.type == "state_laws" for kept_action in kept)
                    or (self.last_state_laws is not None and self.last_state_laws.result == "ok")
                )
            ):
                logger.warning("Suppressed duplicate state_laws action")
                diagnostics.summary("state_laws.suppressed", result="duplicate")
                continue
            if action.type == "say_radio" and action.channel in radio_channels:
                logger.warning("Suppressed additional radio reply in channel=%s", action.channel)
                diagnostics.summary(
                    "communication.suppressed", result="multiple_radio_replies", channel=action.channel
                )
                continue
            matches = [
                dispatch
                for response in self.responses
                if enabled
                and not tick.events
                and not tick.dropped_events
                and response.epoch == self.epoch
                and self.sequence - response.sequence <= GUARD_WINDOW
                for dispatch in response.dispatches
                if action.type == "say_radio"
                and dispatch.action.type == "say_radio"
                and dispatch.action.channel == action.channel
                and dispatch.normalized_text == normalize(action.message)
            ]
            duplicate = bool(matches) and matches[-1].result == "ok"
            if duplicate:
                digest = hashlib.sha256(normalize(action.message).encode()).hexdigest()
                logger.warning("Suppressed duplicate communication text_sha256=%s", digest)
                diagnostics.summary(
                    "communication.suppressed",
                    result="duplicate",
                    channel=action.channel,
                )
                diagnostics.emit("communication.suppressed", text_sha256=digest)
            else:
                kept.append(action)
                if action.type == "say_radio":
                    radio_channels.add(action.channel)
        return kept

    def record(
        self, tick: TickRequest, actions: list[Action], pending_events: list[Event] | None = None
    ) -> None:
        observations = [
            {
                "type": event.type,
                "event_id": html.escape(event.event_id, quote=True) if event.event_id else None,
            }
            for event in [*tick.events, *(pending_events or [])]
        ]
        self.responses.append(
            Response(
                tick_id=tick.tick_id,
                sequence=self.sequence,
                epoch=self.epoch,
                dispatches=[
                    Dispatch(
                        action,
                        normalized_text=normalize(action.message)
                        if action.type in {"say_radio", "ai_announcement", "pda_message"}
                        else None,
                    )
                    for action in actions
                ],
                observations=observations,
            )
        )
        for dispatch in self.responses[-1].dispatches:
            if dispatch.action.type == "state_laws":
                self.last_state_laws = dispatch
