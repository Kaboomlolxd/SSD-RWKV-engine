"""Bounded FIFO microbatching for independent greedy completions."""
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Thread
from time import monotonic
from typing import Any
from itertools import count

from rwkv_ssd.runtime.generation_control import GenerationCancelled


class QueueFull(RuntimeError):
    pass


@dataclass
class Request:
    prompt: str
    count: int
    deadline: float | None
    arrived: float = field(default_factory=monotonic)
    result: Future = field(default_factory=Future)


class SharedQueue:
    def __init__(self, engine: Any, size: int, wait_s: float, depth: int) -> None:
        self.engine, self.size, self.wait_s, self.depth = engine, size, wait_s, depth
        self.default_tokens = int(engine.config.max_tokens)
        self._condition = Condition()
        self._pending: deque[Request] = deque()
        self._closed = False
        self._batch_ids = count(1)
        self._thread = Thread(target=self._run, name="shared-inference", daemon=True)
        self._thread.start()

    def snapshot(self) -> dict[str, int]:
        with self._condition:
            return {"max_batch_size": self.size, "max_queue": self.depth, "queued": len(self._pending)}

    def submit(self, prompt: str, count: int, timeout_s: float) -> Request:
        request = Request(prompt, count, monotonic() + timeout_s if timeout_s > 0 else None)
        with self._condition:
            if self._closed or len(self._pending) >= self.depth:
                raise QueueFull("shared generation queue is full or closed")
            self._pending.append(request)
            self._condition.notify()
        return request

    def close(self) -> None:
        with self._condition:
            self._closed = True
            for request in self._pending:
                request.result.cancel()
            self._pending.clear()
            self._condition.notify_all()
        self._thread.join()

    def _take(self) -> list[Request]:
        with self._condition:
            while not self._closed:
                if not self._pending:
                    self._condition.wait()
                    continue
                head = self._pending[0]
                if head.result.cancelled():
                    self._pending.popleft()
                    continue
                now = monotonic()
                cutoff = min(head.arrived + self.wait_s, head.deadline or float("inf"))
                n = 0
                # Preserve FIFO order, including across unlike output budgets.
                for item in self._pending:
                    if item.count != head.count or n == self.size:
                        break
                    n += 1
                if n == len(self._pending) and n < self.size and now < cutoff:
                    self._condition.wait(cutoff - now)
                    continue
                return [self._pending.popleft() for _ in range(n)]
            return []

    def _run(self) -> None:
        while batch := self._take():
            active = []
            began = monotonic()
            for item in batch:
                if not item.result.set_running_or_notify_cancel():
                    continue
                if item.deadline is not None and began >= item.deadline:
                    item.result.set_exception(GenerationCancelled("request deadline exceeded"))
                else:
                    active.append(item)
            if not active:
                continue
            try:
                if len(active) == 1:
                    original = self.engine.config.max_tokens
                    try:
                        self.engine.config.max_tokens = active[0].count
                        outputs = [self.engine.generate_tokens(active[0].prompt, greedy=True,
                                                               deadline=active[0].deadline)]
                    finally:
                        self.engine.config.max_tokens = original
                else:
                    outputs = self.engine.generate_batch_tokens([x.prompt for x in active], max_tokens=active[0].count)
                if len(outputs) != len(active):
                    raise RuntimeError("shared generation returned an unexpected number of completions")
                prepared = [(self.engine.backend.decode_text(ids), self.engine._prompt_token_count(item.prompt), len(ids))
                            for item, ids in zip(active, outputs)]
                provider_bytes = int(self.engine.metrics.to_dict()["streamed_bytes"])
                batch_id = next(self._batch_ids)
                finished = monotonic()
            except Exception as exc:
                for item in active:
                    item.result.set_exception(exc)
                continue
            for item, (text, prompt_count, count) in zip(active, prepared):
                if item.deadline is not None and finished >= item.deadline:
                    item.result.set_exception(GenerationCancelled("request deadline exceeded"))
                else:
                    item.result.set_result((text, {
                        "prompt_tokens": prompt_count, "tokens_generated": count,
                        "queue_wait_s": began - item.arrived, "total_wall_s": finished - began,
                        "shared_batch_size": len(active),
                        "shared_batch_id": batch_id,
                        "shared_batch_provider_bytes": provider_bytes,
                    }))
