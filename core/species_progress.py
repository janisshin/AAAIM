"""Internal event delivery for the species annotation workflow."""

import logging
from typing import Any, Callable, Dict


ProgressCallback = Callable[[Dict[str, Any]], None]
logger = logging.getLogger(__name__)


class SpeciesProgress:
    def __init__(self, callback: ProgressCallback):
        self.callback = callback
        self.method = ""
        self.active = {}

    def _emit(self, stage, unit, state, counts):
        event = dict(stage=stage, state=state, method=self.method, unit=unit, **counts)
        try:
            self.callback(event)
        except Exception:
            logger.warning("Species progress callback failed", exc_info=True)

    def start(self, stage, **totals):
        self.active[stage] = {
            unit: dict(completed=0, total=total, skipped=0, failed=0)
            for unit, total in totals.items()
        }
        for unit, counts in self.active[stage].items():
            self._emit(stage, unit, "running", counts)

    def advance(self, stage, unit, *, completed=0, skipped=0, failed=0):
        counts = self.active[stage][unit]
        counts["completed"] += completed
        counts["skipped"] += skipped
        counts["failed"] += failed
        self._emit(stage, unit, "running", counts)

    def normalized(self, species_ids, synonyms):
        completed = sum(sid in synonyms for sid in species_ids)
        self.advance("normalization", "species",
                     completed=completed, failed=len(species_ids) - completed)
        if completed:
            self.advance("normalization", "batch", completed=1)
        else:
            self.advance("normalization", "batch", failed=1)

    def end(self, stage, state=None):
        for unit, counts in self.active.pop(stage).items():
            terminal = state
            if terminal == "failed" and counts["total"] == 0:
                terminal = "skipped"
            if terminal is None:
                if counts["failed"]:
                    terminal = "partial" if counts["completed"] else "failed"
                else:
                    terminal = "completed" if counts["completed"] else "skipped"
            self._emit(stage, unit, terminal, counts)

    def skip(self, stage, unit, total):
        self._emit(stage, unit, "skipped",
                   dict(completed=0, total=total, skipped=total, failed=0))

    def finish(self, stage, unit):
        self.active[stage][unit]["completed"] = 1
        self.end(stage)

    def fail(self):
        for stage in reversed(list(self.active)):
            self.end(stage, "failed")
