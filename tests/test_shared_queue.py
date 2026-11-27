from threading import Event
from types import SimpleNamespace

import pytest

from app.shared_queue import QueueFull, SharedQueue


class FakeEngine:
    def __init__(self):
        self.config = SimpleNamespace(max_tokens=9)
        self.metrics = SimpleNamespace(to_dict=lambda: {"streamed_bytes": 100})
        self.backend = SimpleNamespace(decode_text=lambda ids: ','.join(map(str, ids)))
        self.calls = []
        self.started = Event()
        self.release = Event()

    def generate_tokens(self, prompt, **options):
        count = self.config.max_tokens
        self.calls.append(([prompt], count))
        if prompt == 'block':
            self.started.set()
            assert self.release.wait(3)
        return [int(prompt) if prompt != 'block' else 0] * count

    def generate_batch_tokens(self, prompts, *, max_tokens):
        self.calls.append((prompts, max_tokens))
        return [[int(prompt)] * max_tokens for prompt in prompts]

    def _prompt_token_count(self, prompt):
        return len(prompt)


def test_fifo_batches_same_budget_and_restores_default():
    engine = FakeEngine()
    queue = SharedQueue(engine, 3, 0, 4)
    try:
        first = queue.submit('block', 1, 3)
        assert engine.started.wait(3)
        later = [queue.submit(str(i), count, 3) for i, count in enumerate((2, 2, 1, 2), 1)]
        with pytest.raises(QueueFull):
            queue.submit('5', 2, 3)
        assert queue.default_tokens == 9
        engine.release.set()
        assert first.result.result(3)[0] == '0'
        result = [r.result.result(3) for r in later]
        assert [text for text, _ in result] == ['1,1', '2,2', '3', '4,4']
        assert [m['tokens_generated'] for _, m in result] == [2, 2, 1, 2]
        assert [m['shared_batch_size'] for _, m in result] == [2, 2, 1, 1]
        assert [m['shared_batch_id'] for _, m in result] == [2, 2, 3, 4]
        assert engine.calls == [(['block'], 1), (['1', '2'], 2), (['3'], 1), (['4'], 2)]
        assert engine.config.max_tokens == 9
    finally:
        engine.release.set()
        queue.close()


def test_cancelled_pending_request_never_reaches_engine():
    engine = FakeEngine()
    queue = SharedQueue(engine, 2, 0, 4)
    try:
        queue.submit('block', 1, 3)
        assert engine.started.wait(3)
        cancelled = queue.submit('1', 1, 3)
        assert cancelled.result.cancel()
        following = queue.submit('2', 1, 3)
        engine.release.set()
        assert following.result.result(3)[0] == '2'
        assert engine.calls == [(['block'], 1), (['2'], 1)]
    finally:
        engine.release.set()
        queue.close()
    with pytest.raises(QueueFull):
        queue.submit('3', 1, 3)


def test_size_one_never_groups_queued_requests():
    engine = FakeEngine()
    queue = SharedQueue(engine, 1, 10, 4)
    try:
        first = queue.submit('block', 1, 3)
        assert engine.started.wait(3)
        second = queue.submit('1', 2, 3)
        third = queue.submit('2', 2, 3)
        engine.release.set()
        results = [r.result.result(3) for r in (first, second, third)]
        assert [t for t, _ in results] == ['0', '1,1', '2,2']
        assert [m['shared_batch_size'] for _, m in results] == [1, 1, 1]
        assert [m['shared_batch_id'] for _, m in results] == [1, 2, 3]
        assert engine.calls == [(['block'], 1), (['1'], 2), (['2'], 2)]
    finally:
        engine.release.set()
        queue.close()
