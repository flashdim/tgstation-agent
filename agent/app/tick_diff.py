"""Detect ticks that add no new information for the model."""

import hashlib
import json

from app.protocol import CameraDestination, TickRequest


class TickDiff:
    """Track the last successfully handled model context for one round."""

    def __init__(self) -> None:
        self._baseline: bytes | None = None
        self.retry_required = False

    @staticmethod
    def _context(
        tick: TickRequest,
        destinations: list[CameraDestination] | None,
        destinations_truncated: bool,
    ) -> bytes:
        entities = []
        if tick.snapshot is not None:
            entities = [
                {
                    **entity.model_dump(mode="json"),
                    "state": sorted(entity.state),
                }
                for entity in sorted(tick.snapshot.entities, key=lambda item: item.ref)
            ]
        context = {
            "laws": [law.model_dump(mode="json") for law in tick.laws],
            "status": tick.status.model_dump(mode="json"),
            "station_name": tick.station_name,
            # Issue #252: the per-tick radio vocabulary is part of the model context
            # (the standing directive quotes it), so a changed channel list means new
            # information and must force regeneration instead of an unchanged skip.
            "radio_channels": sorted(tick.radio_channels or ()),
            "camera": {
                "area": tick.camera.area,
                "camera_ref": tick.camera.camera_ref,
                "x": tick.camera.x,
                "y": tick.camera.y,
                "z": tick.camera.z,
                "destinations": (
                    [
                        {"ref": item.ref, "name": item.name}
                        for item in sorted(destinations, key=lambda item: item.ref)
                    ]
                    if destinations is not None
                    else None
                ),
                "destinations_truncated": destinations_truncated,
            },
            "snapshot": {
                "available": tick.snapshot is not None,
                "entities": entities,
                "truncated": tick.snapshot.truncated if tick.snapshot is not None else False,
            },
            "photos": (
                [
                    {"ref": photo.ref, "name": photo.name}
                    for photo in sorted(tick.photos or (), key=lambda item: item.ref)
                ]
                if tick.photos is not None
                else None
            ),
        }
        encoded = json.dumps(context, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).digest()

    def should_skip(
        self,
        tick: TickRequest,
        destinations: list[CameraDestination] | None,
        destinations_truncated: bool,
        *,
        has_pending_events: bool,
        followup_pending: bool,
    ) -> bool:
        current = self._context(tick, destinations, destinations_truncated)
        if self._baseline is None:
            return False
        if (
            self.retry_required
            or tick.tick_id in {9, 10}
            or tick.events
            or tick.dropped_events
            or tick.action_results
            or has_pending_events
            or followup_pending
        ):
            return False
        return current == self._baseline

    def commit(
        self,
        tick: TickRequest,
        destinations: list[CameraDestination] | None,
        destinations_truncated: bool,
    ) -> None:
        self._baseline = self._context(tick, destinations, destinations_truncated)
        self.retry_required = False

    def require_retry(self) -> None:
        self.retry_required = True
