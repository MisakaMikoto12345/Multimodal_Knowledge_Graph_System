"""Task scheduler — lightweight async scheduling for periodic graph maintenance.

Uses asyncio-based scheduling instead of Celery, keeping it dependency-free.
For production deployments, this can be swapped out for Celery workers.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ScheduledTask(BaseModel):
    """Definition of a periodic task."""
    name: str
    description: str = ""
    interval_seconds: int = 3600
    enabled: bool = True
    last_run: datetime | None = None
    run_count: int = 0
    last_error: str | None = None


class TaskScheduler:
    """Lightweight asyncio-based task scheduler for graph maintenance."""

    def __init__(self):
        self._tasks: dict[str, ScheduledTask] = {}
        self._handlers: dict[str, Callable[[], Coroutine]] = {}
        self._running: bool = False
        self._runner_task: asyncio.Task | None = None

    def register(
        self,
        name: str,
        handler: Callable[[], Coroutine],
        interval_seconds: int = 3600,
        description: str = "",
    ) -> ScheduledTask:
        """Register a periodic task."""
        task = ScheduledTask(
            name=name,
            description=description,
            interval_seconds=interval_seconds,
        )
        self._tasks[name] = task
        self._handlers[name] = handler
        return task

    def unregister(self, name: str) -> bool:
        removed = name in self._tasks
        self._tasks.pop(name, None)
        self._handlers.pop(name, None)
        return removed

    def enable(self, name: str) -> None:
        if name in self._tasks:
            self._tasks[name].enabled = True

    def disable(self, name: str) -> None:
        if name in self._tasks:
            self._tasks[name].enabled = False

    def list_tasks(self) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self._tasks.values()]

    async def run_task_now(self, name: str) -> dict[str, Any]:
        """Manually trigger a task immediately."""
        if name not in self._handlers:
            return {"success": False, "error": f"Task '{name}' not found"}
        task_def = self._tasks[name]
        try:
            await self._handlers[name]()
            task_def.last_run = datetime.now(timezone.utc)
            task_def.run_count += 1
            task_def.last_error = None
            return {"success": True, "task": name, "run_at": task_def.last_run.isoformat()}
        except Exception as e:
            task_def.last_error = str(e)
            logger.error("Task '%s' failed: %s", name, e)
            return {"success": False, "error": str(e)}

    def start(self) -> None:
        """Start the background scheduler loop."""
        if self._running:
            return
        self._running = True
        self._runner_task = asyncio.ensure_future(self._run_loop())
        logger.info("Task scheduler started with %d tasks", len(self._tasks))

    def stop(self) -> None:
        """Stop the background scheduler loop."""
        self._running = False
        if self._runner_task:
            self._runner_task.cancel()
            self._runner_task = None
        logger.info("Task scheduler stopped")

    async def _run_loop(self) -> None:
        while self._running:
            now = datetime.now(timezone.utc)
            for name, task_def in self._tasks.items():
                if not task_def.enabled:
                    continue
                handler = self._handlers.get(name)
                if handler is None:
                    continue

                should_run = False
                if task_def.last_run is None:
                    should_run = True
                else:
                    elapsed = (now - task_def.last_run).total_seconds()
                    if elapsed >= task_def.interval_seconds:
                        should_run = True

                if should_run:
                    try:
                        await handler()
                        task_def.last_run = now
                        task_def.run_count += 1
                        task_def.last_error = None
                        logger.info("Scheduled task '%s' completed (run #%d)", name, task_def.run_count)
                    except Exception as e:
                        task_def.last_error = str(e)
                        logger.error("Scheduled task '%s' failed: %s", name, e)

            await asyncio.sleep(60)
