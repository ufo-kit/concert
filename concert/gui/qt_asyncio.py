"""qasync loop with a running-loop context during its final Qt event drain."""
import asyncio

from qasync import QEventLoop as BaseQEventLoop


class QEventLoop(BaseQEventLoop):
    """Work around qasync 0.28's post-run event dispatch (upstream issue #176).

    qasync processes pending Qt events after run_forever clears the running
    loop. Those events can step asyncio tasks, which Python 3.14 rejects
    without the correct running-loop context, stranding the affected tasks.
    """

    def run_until_complete(self, future):
        if self.is_running():
            raise RuntimeError('Event loop already running')
        previous_loop = asyncio.events._get_running_loop()
        self._draining_events = True
        try:
            return super().run_until_complete(future)
        finally:
            self._draining_events = False
            asyncio.events._set_running_loop(previous_loop)

    def run_forever(self):
        try:
            return super().run_forever()
        finally:
            if getattr(self, '_draining_events', False):
                asyncio.events._set_running_loop(self)
