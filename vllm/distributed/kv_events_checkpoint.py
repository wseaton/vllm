# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recreate KV event transports around a drained process checkpoint."""

import time

from vllm.config.kv_events import KVEventsConfig, PublisherConfig
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    EventBatch,
    EventPublisher,
    EventPublisherFactory,
    KVEventBatch,
)


class CheckpointEventPublisher(EventPublisher):
    supports_checkpoint = True

    def __init__(
        self, config: KVEventsConfig, data_parallel_rank: int, *, defer: bool
    ) -> None:
        super().__init__(data_parallel_rank, config)
        self._config = config
        self._publisher: EventPublisher | None = None
        if not defer:
            self._publisher = EventPublisherFactory.create(config, data_parallel_rank)

    def publish(self, events: EventBatch) -> None:
        if self._publisher is not None:
            self._publisher.publish(events)

    def get_publisher_config(self) -> PublisherConfig | None:
        if self._publisher is None:
            return None
        return self._publisher.get_publisher_config()

    def shutdown(self) -> None:
        if self._publisher is not None:
            self._publisher.shutdown()
            self._publisher = None

    def checkpoint_prepare(self) -> None:
        self.shutdown()

    def checkpoint_restore(self) -> None:
        if self._publisher is not None:
            return
        self._publisher = EventPublisherFactory.create(
            self._config, self._data_parallel_rank
        )
        self._publisher.publish(
            KVEventBatch(ts=time.time(), events=[AllBlocksCleared()])
        )
