"""Loop affinity and cancellation-safe ownership for GUI resources."""
import asyncio


class AsyncOwner:
    def __init__(self):
        self._loop = None
        self._shutdown_task = None

    def owning_loop(self):
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError('GUI resource belongs to a different asyncio event loop')
        return loop

    async def shutdown(self):
        loop = self.owning_loop()
        if self._shutdown_task is None:
            self._shutdown_task = loop.create_task(self._shutdown())
        await asyncio.shield(self._shutdown_task)
