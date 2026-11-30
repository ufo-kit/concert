"""Opening images in external programs."""
import abc
import asyncio
import collections
import multiprocessing as mp
import numpy as np
import os
import time
import logging
from abc import abstractmethod
from queue import Empty, Full
from uuid import uuid4
from typing import Callable, Optional, Tuple

from concert.experiments.addons.base import OnlineReconstruction

from concert.base import Parameterizable, Parameter
from concert.coroutines.base import background, run_in_executor
from concert.quantities import q


LOG = logging.getLogger(__name__)
_MP_CTX = mp.get_context('spawn')


def _start_command(program, image):
    """
    Create a tmp file for dumping the *image* and use *program*
    to open that image. Use *writer* for writing the iamge to the disk.
    """
    import os
    import tempfile
    from subprocess import Popen
    from concert.storage import write_tiff

    tmp_file = tempfile.mkstemp()[1]
    try:
        full_path = write_tiff(tmp_file, image)
        with Popen([program, full_path]) as process:
            process.wait()
    finally:
        os.remove(full_path)


def imagej(image, path="imagej"):
    """
    imagej(image, path="imagej")

    Open *image* in ImageJ found by *path*.
    """
    def start_command(program, image):
        """
        Create a tmp file for dumping the *image* and use *program*
        to open that image. Use *writer* for writing the iamge to the disk.
        """
        import tempfile
        from concert.storage import write_tiff
        from subprocess import Popen

        tmp_file = tempfile.mkstemp()[1]
        try:
            full_path = write_tiff(tmp_file, image)
            with Popen([program, full_path]) as process:
                process.wait()
        finally:
            os.remove(full_path)
            LOG.debug('Temporary file removed')

    # Do not make a daemon process to make sure the interpreter waits for it to exit, i.e. the
    # *finally* will be called and temp file deleted.
    proc = _MP_CTX.Process(target=_start_command, args=(path, image), daemon=False)
    proc.start()


class ViewerBase(Parameterizable):

    """
    A base class for data viewer which sends commands to a backend-specific updater which runs in a
    separate process.
    """

    force = Parameter(help='Make sure every item is displayed')
    title = Parameter(help='Title')

    async def __ainit__(self, *, force: bool = False, title: str = "", **kwargs):
        await super().__ainit__(**kwargs)
        self._force = force
        self._title = title
        self._queue = _MP_CTX.Queue()
        # This prevents hanging in the case we exit the session after something is put in the queue
        # and before it is consumed.
        self._queue.cancel_join_thread()
        self._paused = False
        # To be set up by an actual implementation which runs the drawing backed in a separate
        # process
        self._proc = None
        # __del__ is not going to help because it's never called from our concert session

    async def _set_force(self, value):
        self._force = value

    async def _get_force(self):
        return self._force

    async def _set_title(self, value):
        self._title = value
        self._queue.put(('title', value))

    async def _get_title(self):
        return self._title

    @background
    async def __call__(self, producer, size=0, force=None):
        """
        Display stream from *producer*. If *size* is specified, stop after displaying *size* items.
        If *force* is True make sure the item is displayed, if False it may be skipped if there is
        something in the queue waiting to be shown, if it is None, the viewer's *force* parameter is
        used.
        """
        i = 0

        async for item in producer:
            if not size or i < size:
                await self.show(item, force=self._force if force is None else force)

            i += 1

    @background
    async def show(self, item, force=False):
        """Push *item* to the queue for display in a separate proces. If *force* is True make sure
        the item is displayed, otherwise it may be skipped if there is something in the queue
        waiting to be shown.
        """
        # If the circumstances allow it, push the item to the queue for display
        # This must happen before instantiation of the updater below because _show may raise
        # exception, in which case we don't want the updater to have started yet.
        if not self._paused and (not self._queue.qsize() or force or not self._proc):
            await run_in_executor(self._show, item)

        self._ensure_updater_runs()

    def pause(self):
        """Pause, no images are dispayed but image commands work."""
        self._paused = True

    def resume(self):
        """Resume the viewer."""
        self._paused = False

    def subscribe(self, address):
        self._ensure_updater_runs()
        self._queue.put(('subscribe', address))

    def unsubscribe(self):
        if self._proc and self._proc.is_alive():
            self._queue.put(('unsubscribe', None))

    def _ensure_updater_runs(self):
        """
        If there is no updater or it has been stopped, instantiate it and start it in a process.
        """
        if not (self._proc and self._proc.is_alive()):
            updater = self._make_updater()
            self._proc = _MP_CTX.Process(target=updater.run, daemon=True)
            self._proc.start()
            # Make sure that all control commands, like changing colormap, have been processed
            while self._queue.qsize():
                time.sleep(0.01)

    @abstractmethod
    def _show(self, item):
        """Implementation of pushing *item* to the display queue."""
        ...

    @abstractmethod
    def _make_updater(self):
        """Updater factory method."""
        ...


class PyplotViewer(ViewerBase):

    """
    Dynamic plot viewer using matplotlib.

    .. py:attribute:: style

        One of matplotlib's linestyle format strings

    .. py:attribute:: plt_kwargs

        Keyword arguments accepted by matplotlib's plot()

    .. py:attribute:: autoscale

        If True, the axes limits will be expanded as needed by the new data,
        otherwise the user needs to rescale the axes

    .. py:attribute:: title

        Plot title
    """

    style = Parameter(help='Line style')
    autoscale = Parameter(help='Autoscale view')

    async def __ainit__(self, *, style: str = "o", plot_kwargs: dict | None = None, autoscale: bool = True, title: str = "",
                        force: bool = False, **kwargs):
        await super().__ainit__(force=force, title=title, **kwargs)
        self._autoscale = autoscale
        self._style = style
        self._plot_kwargs = plot_kwargs

    def _show(self, item):
        """Unravel the *item* for x and y so that it is plotted correctly."""
        try:
            if len(item) != 2:
                raise ValueError('Plotting accepts only (x, y) pairs')
        except TypeError as exc:
            raise ValueError('Plotting accepts only (x, y) pairs') from exc

        if isinstance(item, q.Quantity):
            item = item.magnitude
        first, second = item
        if isinstance(first, q.Quantity):
            first = first.magnitude
        if isinstance(second, q.Quantity):
            second = second.magnitude
        item = (first, second)

        self._queue.put(('plot', item))

    def _make_updater(self):
        return _PyplotUpdater(self._queue, self._style, self._plot_kwargs,
                              self._autoscale, title=self._title)

    def reset(self):
        """Clear the plotted data."""
        self._queue.put(('clear', None))

    async def _get_style(self):
        return self._style

    async def _set_style(self, style):
        """Set line style to *style*."""
        self._queue.put(('style', style))
        self._style = style

    async def _get_autoscale(self):
        return self._autoscale

    async def _set_autoscale(self, autoscale):
        """Set *autoscale* on the axes, can be True or False."""
        self._queue.put(('autoscale', autoscale))
        self._autoscale = autoscale


class ImageViewerBase(ViewerBase):

    """Backend-free base class for displaying images.

    .. py:attribute:: limits

        minimum and maximum gray value (black and white points). Can be a tuple (min, max), 'auto'
        or 'stream'. When 'auto', limits are adjusted for every shown image, when 'stream', limits
        are adjusted on every __call__.

    .. py:attribute:: downsampling

        Display every n-th pixel, which can speed up the viewer

    .. py:attribute:: title

        Image title

    .. py:attribute:: show_refresh_rate

        Whether or not to show refresh rate text directly embedded into the displayed image
    """

    show_refresh_rate = Parameter(help='Display current refresh rate')
    limits = Parameter(help='Black and white point')
    downsampling = Parameter(help='Display only every n-th pixel')
    colormap = Parameter(help='Colormap')


    async def __ainit__(self, *, limits: str = 'stream', downsampling: int = 1, title: str = "",
                        show_refresh_rate: bool = False, force: bool = False, **kwargs):
        await super().__ainit__(force=force, title=title, **kwargs)
        self._show_refresh_rate = show_refresh_rate
        self._downsampling = downsampling
        self._limits = limits
        self._colormap = "gray"

    @background
    async def __call__(self, producer: Callable, size: int = None, force: bool = None):
        # In case limits are set to 'stream' we need to reset clim
        self._queue.put(('clim', self._limits))
        return await super().__call__(producer, size=None, force=force)

    def _show(self, item):
        step = self._downsampling
        if item.ndim >= 3 and item.shape[-1] in (3, 4):
            # Channel-last RGB(A): downsample height and width, not the channels.
            item = item[..., ::step, ::step, :]
        else:
            # Grayscale image or volume: preserve leading axes such as the scan axis.
            item = item[..., ::step, ::step]
        self._queue.put(('image', item))

    async def _get_downsampling(self):
        return self._downsampling

    async def _set_downsampling(self, value):
        if value not in range(1, 21):
            raise ValueError('Downsampling must be from interval [1, 20]')
        self._downsampling = value

    async def _get_limits(self):
        return self._limits

    async def _set_limits(self, limits):
        """
        Minimum and maximum gray value (black and white points). Can be a tuple (min, max), 'auto'
        or 'stream'. When 'auto', limits are adjusted for every shown image, when 'stream', limits
        are adjusted on every __call__.
        """
        if not (limits == 'auto' or limits == 'stream' or limits == 'now' or len(limits) == 2):
            raise ViewerError("limits can be a tuple (min, max), 'auto', 'stream' or 'now'")
        self._queue.put(('clim', limits))
        self._limits = limits

    async def _get_colormap(self):
        return self._colormap

    async def _set_colormap(self, colormap):
        """Set colormp of the shown image to *colormap*."""
        self._colormap = colormap
        self._queue.put(('colormap', colormap))

    async def _get_show_refresh_rate(self):
        return self._show_refresh_rate

    async def _set_show_refresh_rate(self, value):
        if not isinstance(value, bool):
            raise ValueError('boolean value expected')
        self._queue.put(('show-fps', value))
        self._show_refresh_rate = value


class PyQtGraphViewer(ImageViewerBase):

    """Dynamic image viewer using PyQtGraph.

    Drawing methods return string IDs, not Qt objects. Pass an existing ``item_id`` to replace
    an overlay, or use :meth:`remove_overlay` to remove it. Coordinates are in displayed-image
    pixels (after downsampling); overlays persist across images and volume slices. Commands may
    be queued before the first image is shown.

    Mouse events are opt-in via :meth:`set_mouse_events` and received in the calling process via
    :meth:`get_mouse_event` or :meth:`mouse_events`. They observe, rather than consume, normal
    viewer interactions. No Qt objects or callbacks are transferred between processes.
    """

    _MOUSE_EVENTS = frozenset(('move', 'drag', 'press', 'release', 'click', 'double-click'))

    async def __ainit__(self, **kwargs):
        await super().__ainit__(**kwargs)
        self._overlays = {}
        self._mouse_event_types = ()
        self._mouse_move_interval = 0.05
        # Separate motion traffic so it cannot fill the queue used for clicks and buttons.
        self._mouse_queue = _MP_CTX.Queue(maxsize=128)
        self._mouse_motion_queue = _MP_CTX.Queue(maxsize=1)
        self._mouse_queue.cancel_join_thread()
        self._mouse_motion_queue.cancel_join_thread()

    def _make_updater(self):
        return _PyQtGraphUpdater(self._queue, limits=self._limits, title=self._title,
                                 show_refresh_rate=self._show_refresh_rate,
                                 colormap=self._colormap,
                                 mouse_queue=self._mouse_queue,
                                 mouse_motion_queue=self._mouse_motion_queue,
                                 mouse_event_types=self._mouse_event_types,
                                 mouse_move_interval=self._mouse_move_interval,
                                 overlays=self._overlays.copy())

    @staticmethod
    def _point(value):
        try:
            x, y = value
            point = (float(x), float(y))
        except (TypeError, ValueError) as exc:
            raise ValueError('Coordinates must be a pair of finite numbers') from exc
        if not all(np.isfinite(point)):
            raise ValueError('Coordinates must be a pair of finite numbers')
        return point

    @staticmethod
    def _color(value):
        # Keep the wire format independent of Qt and reject GUI objects before queueing them.
        if isinstance(value, str):
            return value
        if isinstance(value, (tuple, list)) and len(value) in (3, 4):
            if all(isinstance(v, int) and 0 <= v <= 255 for v in value):
                return tuple(value)
        raise ValueError('Color must be a name, hex string, or RGB/RGBA tuple of bytes')

    def _draw_overlay(self, kind, geometry, *, color, width=1, fill=None, item_id=None):
        color = self._color(color)
        fill = None if fill is None else self._color(fill)
        width = float(width)
        if not np.isfinite(width) or width <= 0:
            raise ValueError('Width must be a positive finite number')
        if item_id is None:
            item_id = uuid4().hex
        if not isinstance(item_id, str) or not item_id:
            raise ValueError('Overlay ID must be a nonempty string')
        spec = dict(kind=kind, geometry=geometry, color=color, width=width, fill=fill)
        self._overlays[item_id] = spec
        self._queue.put(('draw-overlay', (item_id, spec)))
        return item_id

    def draw_line(self, start, end, *, color='red', width=1, item_id=None):
        """Draw a line from *start* to *end*, each an ``(x, y)`` pair, and return its ID."""
        return self._draw_overlay('line', (self._point(start), self._point(end)),
                                  color=color, width=width, item_id=item_id)

    def draw_rectangle(self, position, size, *, color='red', width=1, fill=None, item_id=None):
        """Draw a rectangle at *position* with ``(width, height)`` *size* and return its ID."""
        return self._draw_shape('rectangle', position, size, color, width, fill, item_id)

    def draw_ellipse(self, position, size, *, color='red', width=1, fill=None, item_id=None):
        """Draw an ellipse inside the rectangle given by *position* and *size*."""
        return self._draw_shape('ellipse', position, size, color, width, fill, item_id)

    def _draw_shape(self, kind, position, size, color, width, fill, item_id):
        position, size = self._point(position), self._point(size)
        if any(value <= 0 for value in size):
            raise ValueError('Size must contain positive numbers')
        return self._draw_overlay(kind, (position, size), color=color, width=width,
                                  fill=fill, item_id=item_id)

    def draw_text(self, text, position, *, color='red', font_size=12, anchor=(0, 0), item_id=None):
        """Draw plain *text* at *position* and return its ID. Font size is in points.

        *anchor* specifies which fraction of the text box is placed at *position*; ``(0, 0)``
        is the top-left corner and ``(0.5, 0.5)`` centers the text.
        """
        if not isinstance(text, str):
            raise ValueError('Text must be a string')
        font_size = float(font_size)
        if not np.isfinite(font_size) or font_size <= 0:
            raise ValueError('Font size must be a positive finite number')
        return self._draw_overlay('text', (text, self._point(position), font_size,
                                          self._point(anchor)), color=color, item_id=item_id)

    def remove_overlay(self, item_id):
        """Remove an overlay by ID. Removing an unknown ID is harmless."""
        self._overlays.pop(item_id, None)
        self._queue.put(('remove-overlay', item_id))

    def clear_overlays(self):
        """Remove all user overlays, leaving the image and FPS indicator intact."""
        self._overlays.clear()
        self._queue.put(('clear-overlays', None))

    def set_mouse_events(self, events=('click',), *, move_interval=0.05):
        """Enable the given event types; pass ``()`` to disable forwarding.

        Types are ``move``, ``drag``, ``press``, ``release``, ``click`` and ``double-click``.
        Motion is throttled to *move_interval* seconds and dropped if its queue is full.
        Button events have a separate bounded queue (128 entries); overflow is also dropped,
        never blocking the GUI. Already queued events remain available after disabling.
        """
        if isinstance(events, str):
            events = (events,)
        events = tuple(events)
        if any(event not in self._MOUSE_EVENTS for event in events):
            raise ValueError(f'Mouse event types must be from {sorted(self._MOUSE_EVENTS)}')
        move_interval = float(move_interval)
        if not np.isfinite(move_interval) or move_interval < 0:
            raise ValueError('Move interval must be a nonnegative finite number')
        self._mouse_event_types = events
        self._mouse_move_interval = move_interval
        self._queue.put(('mouse-events', (events, move_interval)))

    @background
    async def get_mouse_event(self, timeout=None):
        """Wait for a mouse event without blocking the asyncio loop.

        Return a plain dictionary containing ``type``, ``x``, ``y`` (fractional pixel coordinates),
        ``z`` (slice index, or None for 2D), ``button`` (name or None), ``buttons`` and ``modifiers``
        (tuples of names), and a monotonic ``timestamp``. Coordinates outside the image are ignored.
        Button events take priority over motion, so delivery is not globally time-ordered.
        Only one consumer should read events. Raise TimeoutError if *timeout* seconds elapse.
        Cancellation leaves unread events in the queues.
        """
        if timeout is not None and (not np.isfinite(timeout) or timeout < 0):
            raise ValueError('Timeout must be a nonnegative finite number or None')
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            for queue in (self._mouse_queue, self._mouse_motion_queue):
                try:
                    return queue.get_nowait()
                except Empty:
                    pass
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('No mouse event received')
            await asyncio.sleep(0.01)

    async def mouse_events(self):
        """Yield mouse events until the consuming task is cancelled or stops iterating."""
        while True:
            yield await self.get_mouse_event()

    @background
    async def show_reco_scan(self, reco: OnlineReconstruction):
        volume = await reco.get_volume()
        region = await reco.get_region()
        await self.set_title(await reco.get_z_parameter())
        await self.show(volume, force=True)
        self.set_z_region(region)

    @background
    async def play(self, fps=20):
        await self.set_z_index(0)
        self._queue.put(('play', fps))

    @background
    async def set_z_index(self, index):
        """Set the z index for the displayed image."""
        self._queue.put(('z-index', index))

    def set_z_region(self, region):
        """Set the z region for the displayed image."""
        self._queue.put(('z-region', region))

    async def _set_colormap(self, colormap):
        import pyqtgraph as pg

        colormaps = pg.colormap.listMaps()
        for source in ["matplotlib", "colorcet"]:
            try:
                colormaps += pg.colormap.listMaps(source)
            except:
                pass

        if colormap not in colormaps:
            raise ViewerError("colormap must be one of {}".format(", ".join(colormaps)))
        await super()._set_colormap(colormap)

class PyplotImageViewer(ImageViewerBase):

    """Dynamic image viewer using matplotlib.

    .. py:attribute:: imshow_kwargs

        matplotlib's imshow keyword arguments

    .. py:attribute:: fast

        Whether to use the fast version without colorbar

    """

    async def __ainit__(self, *, imshow_kwargs: dict | None = None, fast: bool = True, limits: str = 'stream',
                        downsampling: int = 1, title: str = "", show_refresh_rate: bool = False, force: bool = False, **kwargs):
        await super().__ainit__(limits=limits, downsampling=downsampling, title=title,
                                show_refresh_rate=show_refresh_rate, force=force, **kwargs)
        self._has_colorbar = not fast
        self._imshow_kwargs = {} if imshow_kwargs is None else imshow_kwargs
        self._make_imshow_defaults()

    def _make_updater(self):
        if self._has_colorbar:
            return _PyplotImageUpdater(
                self._queue, self._imshow_kwargs, limits=self._limits, title=self._title,
                show_refresh_rate=self._show_refresh_rate
            )
        return _SimplePyplotImageUpdater(
            self._queue, self._imshow_kwargs, limits=self._limits, title=self._title,
            show_refresh_rate=self._show_refresh_rate
        )

    def reset(self):
        """Reset the viewer's state."""
        self._queue.put(('reset', None))

    def _make_imshow_defaults(self):
        """Override matplotlib's image showing defafults."""
        if "cmap" not in self._imshow_kwargs:
            self._imshow_kwargs["cmap"] = 'gray'
        self._colormap = self._imshow_kwargs["cmap"]
        if "interpolation" not in self._imshow_kwargs:
            self._imshow_kwargs["interpolation"] = "nearest"


class _ImageUpdaterBase(abc.ABC):

    """Image updated base."""
    def __init__(self):
        self._receiver = None
        self._loop = None
        self.commands = {
            'subscribe': self.subscribe,
            'unsubscribe': self.unsubscribe,
            'title': self.change_title
        }

    def subscribe(self, address):
        import asyncio
        from concert.networking.base import ZmqReceiver
        if not self._loop:
            self._loop = asyncio.get_event_loop()
        if self._receiver:
            self.unsubscribe()
        self._receiver = ZmqReceiver(endpoint=address, reliable=False, rcvhwm=1)

    def recv_array(self):
        available = self._loop.run_until_complete(self._receiver.is_message_available())

        if available:
            meta, image = self._loop.run_until_complete(self._receiver.receive_image())
            if image is None:
                # No actual image data available
                available = False
            else:
                self.commands['image'](image)

        return available

    def unsubscribe(self, arg):
        if self._receiver:
            self._receiver.close()
        self._receiver = None


class _PyQtGraphUpdater(_ImageUpdaterBase):

    """Fast PyQtGraph-based image viewing backend."""

    def __init__(self, queue: mp.Queue, limits: str = 'stream', title: str = "",
                 show_refresh_rate: bool = False, force: bool = False, colormap: str = "gray",
                 *, mouse_queue=None,
                 mouse_motion_queue=None, mouse_event_types=(), mouse_move_interval=0.05,
                 overlays=None):
        super().__init__()
        self.queue = queue
        self.title = title
        self.clim = limits
        self.show_refresh_rate = show_refresh_rate
        self.text = None
        self.plot = None
        # main graphics window
        self.view = None
        self.colormap = colormap
        self.last_text_time = time.perf_counter()
        self.last_time = time.perf_counter()
        self.z_region = None
        self.mouse_queue = mouse_queue
        self.mouse_motion_queue = mouse_motion_queue
        self.mouse_event_types = mouse_event_types
        self.mouse_move_interval = mouse_move_interval
        self._last_motion_time = -float('inf')
        self._mouse_filter = None
        self._overlay_specs = {} if overlays is None else overlays.copy()
        self._overlay_items = {}
        self.commands.update(
            {
                'image': self.proces_image,
                'clim': self.update_limits,
                'show-fps': self.toggle_show_refresh_rate,
                'z-region': self.set_z_region,
                'colormap': self.set_colormap,
                'play': self.play,
                'z-index': self.set_z_index,
                'draw-overlay': self.draw_overlay,
                'remove-overlay': self.remove_overlay,
                'clear-overlays': self.clear_overlays,
                'mouse-events': self.set_mouse_events,
            }
        )
        self._last_mouse_position = None

    def process(self):
        """Process commands from queue."""
        try:
            cmd, item = self.queue.get(timeout=0.01)
            self.commands[cmd](item)
        except Empty:
            # Taking orders has priority, but if no order is available on the queu then receive an
            # image if subscribed
            if self._receiver:
                self.recv_array()

    def update_all(self, image):
        """Display *image*."""
        now = time.perf_counter()
        self.view.setImage(image, autoLevels=self.clim == 'auto', autoHistogramRange=self.clim == 'auto',
                           autoRange=False)
        if self.clim == 'stream':
            self.clim = (float(image.min()), float(image.max()))
            self.sync_image_and_clim()

        if self.show_refresh_rate:
            if now - self.last_text_time > 0.5:
                fps = 1 / (now - self.last_time)
                self.text.setPos(image.shape[1] / 2, 0)
                self.text.setText(f'{fps:5.1f} FPS')
                self.last_text_time = now

        if not self.view.isVisible():
            self.view.show()

        self.last_time = now

    def play(self, fps):
        self.view.play(fps)

    def _pg_mouse_moved(self, ev):
        if self.view.imageItem.sceneBoundingRect().contains(ev):
            pos = self.view.imageItem.mapFromScene(ev)
            x = int(np.floor(pos.x()))
            y = int(np.floor(pos.y()))
            self._last_mouse_position = (x, y)
            self._update_title()

    def set_mouse_events(self, settings):
        self.mouse_event_types, self.mouse_move_interval = settings

    @staticmethod
    def _button_name(button):
        from pyqtgraph.Qt import QtCore

        for name, enum_name in (('left', 'LeftButton'), ('right', 'RightButton'),
                                ('middle', 'MiddleButton'), ('back', 'BackButton'),
                                ('forward', 'ForwardButton')):
            if button == getattr(QtCore.Qt.MouseButton, enum_name):
                return name
        return None

    def _send_mouse_event(self, kind, position, button, buttons, modifiers):
        from pyqtgraph.Qt import QtCore

        if kind not in self.mouse_event_types or self.view.imageItem.image is None:
            return
        pos = self.view.imageItem.mapFromScene(position)
        image = self.view.imageItem.image
        if not (0 <= pos.x() < image.shape[1] and 0 <= pos.y() < image.shape[0]):
            return
        now = time.monotonic()
        motion = kind in ('move', 'drag')
        if motion and now - self._last_motion_time < self.mouse_move_interval:
            return
        queue = self.mouse_motion_queue if motion else self.mouse_queue
        if queue is None:
            return
        event = dict(type=kind, x=float(pos.x()), y=float(pos.y()),
                     z=self.view.currentIndex if self.view.axes.get('t') is not None else None,
                     button=self._button_name(button),
                     buttons=tuple(name for name, enum_name in
                                   (('left', 'LeftButton'), ('right', 'RightButton'),
                                    ('middle', 'MiddleButton'), ('back', 'BackButton'),
                                    ('forward', 'ForwardButton'))
                                   if buttons & getattr(QtCore.Qt.MouseButton, enum_name)),
                     modifiers=tuple(name for name, enum_name in
                                     (('shift', 'ShiftModifier'), ('control', 'ControlModifier'),
                                      ('alt', 'AltModifier'), ('meta', 'MetaModifier'))
                                     if modifiers & getattr(QtCore.Qt.KeyboardModifier, enum_name)),
                     timestamp=now)
        try:
            queue.put_nowait(event)
        except Full:
            pass
        if motion:
            self._last_motion_time = now

    def _pg_mouse_clicked(self, event):
        # PyQtGraph synthesizes clicks only when a press/release was not a drag.
        if not event.double():
            self._send_mouse_event('click', event.scenePos(), event.button(), event.buttons(),
                                   event.modifiers())

    def _install_mouse_filter(self):
        from pyqtgraph.Qt import QtCore

        updater = self

        class MouseFilter(QtCore.QObject):
            def eventFilter(self, watched, event):
                types = QtCore.QEvent.Type
                kind = {types.GraphicsSceneMousePress: 'press',
                        types.GraphicsSceneMouseRelease: 'release',
                        types.GraphicsSceneMouseDoubleClick: 'double-click',
                        types.GraphicsSceneMouseMove: 'move'}.get(event.type())
                if kind is not None:
                    if kind == 'move' and event.buttons() != QtCore.Qt.MouseButton.NoButton:
                        kind = 'drag'
                    updater._send_mouse_event(kind, event.scenePos(), event.button(),
                                               event.buttons(), event.modifiers())
                return False

        scene = self.view.imageItem.scene()
        self._mouse_filter = MouseFilter(scene)
        scene.installEventFilter(self._mouse_filter)
        scene.sigMouseClicked.connect(self._pg_mouse_clicked)

    def draw_overlay(self, command):
        item_id, spec = command
        self.remove_overlay(item_id)
        self._overlay_specs[item_id] = spec
        if self.view is not None:
            self._make_overlay(item_id, spec)

    def _make_overlay(self, item_id, spec):
        import pyqtgraph as pg
        from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

        geometry = spec['geometry']
        kind = spec['kind']
        if kind == 'text':
            text, position, font_size, anchor = geometry
            item = pg.TextItem(text=text, color=spec['color'], anchor=anchor)
            font = QtGui.QFont()
            font.setPointSizeF(font_size)
            item.setFont(font)
            item.setPos(*position)
        else:
            if kind == 'line':
                start, end = geometry
                item = QtWidgets.QGraphicsLineItem(*start, *end)
            else:
                position, size = geometry
                cls = (QtWidgets.QGraphicsRectItem if kind == 'rectangle'
                       else QtWidgets.QGraphicsEllipseItem)
                item = cls(*position, *size)
                item.setBrush(pg.mkBrush(spec['fill']))
            item.setPen(pg.mkPen(spec['color'], width=spec['width']))
        item.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        item.setAcceptHoverEvents(False)
        item.setZValue(10)
        self.view.addItem(item, ignoreBounds=True)
        item.setParentItem(self.view.imageItem)
        self._overlay_items[item_id] = item

    def remove_overlay(self, item_id):
        self._overlay_specs.pop(item_id, None)
        item = self._overlay_items.pop(item_id, None)
        if item is not None:
            self.view.removeItem(item)

    def clear_overlays(self, _arg=None):
        for item_id in list(self._overlay_specs):
            self.remove_overlay(item_id)

    def _update_title(self):
        if self.view is None or self.view.image is None:
            return
        z_pos = None
        if self.z_region is not None:
            z_pos = self.z_region[0] + self.view.currentIndex * self.z_region[2]

        if self._last_mouse_position:
            x, y = self._last_mouse_position
            image = self.view.imageItem.image
            if 0 <= y < image.shape[0] and 0 <= x < image.shape[1]:
                value = np.asarray(image[y, x])
                if value.ndim:
                    value_text = ', '.join(f'{channel:g}' for channel in value.flat)
                else:
                    value_text = f'{value.item():g}'
                position_info = f'x={x} y={y} [{value_text}]'
            else:
                position_info = ""
        else:
            position_info = ""

        if self.view.axes.get('t') is None:
            self.view.view.setTitle(f'{self.title} {position_info}', bold=True)
        else:
            z_info = f'z={self.view.currentIndex}'
            if z_pos is not None:
                z_info += f' [{z_pos}]'
            self.view.view.setTitle(f'{self.title} {position_info} {z_info}', bold=True)

    def proces_image(self, image):
        """Process current *image* including window setup if it is a first image."""
        import pyqtgraph as pg
        first = False

        if not self.view:
            first = True
            self.plot = pg.PlotItem(title=self.title)
            self.view = pg.ImageView(view=self.plot)
            self.view.imageItem.scene().sigMouseMoved.connect(self._pg_mouse_moved)
            self.view.timeLine.sigPositionChanged.connect(self._update_title)
            self._install_mouse_filter()
            for item_id, spec in self._overlay_specs.items():
                self._make_overlay(item_id, spec)
            self.make_refresh_rate_text()

        self.update_all(image)
        if first:
            self.set_colormap(self.colormap)
        self._update_title()

        if first:
            self.update_limits(self.clim)

    def update_limits(self, clim):
        """Update limits (black and white point)."""
        # Store no matter if there is an image already or not
        self.clim = clim

        if not self.view or self.clim == 'stream':
            # No image has been displayed yet or the limits will be set with the next image
            return

        if clim in ['auto', 'now']:
            # Synchronize histogram range and current image range drawn as lines
            self.view.imageItem.setImage(self.view.imageItem.image, autoLevels=True)
            # Adjust histogram range
            self.view.ui.histogram.autoHistogramRange()
            return

        self.sync_image_and_clim()

    def set_z_index(self, index):
        """Set the z index for the displayed image."""
        if index is not None and not isinstance(index, int):
            raise ValueError('Index must be an integer or None')
        self.view.setCurrentIndex(index)

    def set_z_region(self, region: Optional[Tuple[float, float, float]]):
        """Set the z region for the displayed image."""
        if region is not None and len(region) != 3:
            raise ValueError('Region must be a tuple of 3 values or None')
        self.z_region = region
        self._update_title()

    def set_colormap(self, colormap_name):
        import pyqtgraph as pg
        """Set the colormap of the shown image to *colormap*."""

        self.colormap = colormap_name
        if not self.view:
            return

        colormaps = pg.colormap.listMaps()
        colormap = None
        for source in [None, "matplotlib", "colorcet"]:
            colormaps = pg.colormap.listMaps(source)
            if colormap_name in colormaps:
                colormap = pg.colormap.get(colormap_name, source=source)
                break

        self.view.setColorMap(colormap)
        self.view.updateImage()
        # Synchronize histogram range and current image range drawn as lines
        #self.view.ui.histogram.setLevels(self.clim)
        #self.view.ui.histogram.setLookupTable(colormap)

    def sync_image_and_clim(self):
        self.view.imageItem.setLevels(self.clim)
        # Synchronize histogram range and current image range drawn as lines
        self.view.imageItem.setImage(self.view.imageItem.image, autoLevels=False)
        self.view.ui.histogram.setHistogramRange(*self.clim)

    def toggle_show_refresh_rate(self, value):
        """Show refresh rate or not controlled by *value*."""
        self.show_refresh_rate = value

        if not self.view:
            return

        if value:
            self.make_refresh_rate_text()
        else:
            if self.text:
                self.view.removeItem(self.text)
            self.text = None

    def change_title(self, title):
        self.title = title
        if self.view:
            self.view.view.setTitle(title)

    def make_refresh_rate_text(self):
        """Make text for showing the refresh rate."""
        import pyqtgraph as pg

        if self.text or not self.show_refresh_rate:
            return

        self.text = pg.TextItem(anchor=(0.5, 0), color=(220, 220, 220), fill=(0, 0, 0))
        self.text.setOpacity(0.5)
        if self.view:
            self.view.addItem(self.text)

    def run(self):
        """Start drawing."""
        import pyqtgraph as pg
        from pyqtgraph.Qt import QtCore
        import signal

        signal.signal(signal.SIGINT, signal.SIG_IGN)

        app = pg.Qt.mkQApp()
        # row-major for not transposing the array
        pg.setConfigOptions(antialias=True, imageAxisOrder='row-major')

        timer = QtCore.QTimer()
        timer.timeout.connect(self.process)
        # 0 ms delay -> be as fast as possible
        timer.start(0)
        try:
            app.exec()
        except AttributeError:
            app.exec_()


class _PyplotUpdaterBase(abc.ABC):

    """
    Base class for animating a matploblib figure in a separate process.

    .. py:attribute:: queue

        A multiprocessing queue for receiving commands
    """

    def __init__(self, queue: mp.Queue, title: str = ""):
        self.queue = queue
        self.first = True
        self.title = title
        # A dictionary in form command: method which tells the class what to do
        # for every received command
        self.commands = {'title': self.change_title}

    def process(self, iteration):
        """Get item from queue and process it."""
        try:
            if self.first:
                # Wait as much time as it takes for the first
                # time beacuse we don't want to show a window
                # with no image in it.
                item = self.queue.get()
                self.first = False
            else:
                item = self.queue.get(timeout=0.01)
            cmd, data = item
            self.commands[cmd](data)
            return self.get_artists()
        except Empty:
            self.on_empty()
            return self.get_artists()

    def on_empty(self):
        """Callback on queue timeout."""

    def get_artists(self):
        """
        Abstract function for getting all matplotlib artists which we want
        to redraw. Needs to be implemented by the subclass.
        """
        raise NotImplementedError

    def run(self):
        """
        Run the process, i.e. wait for an image to come to the queue
        and dispaly it. This method is executed in a separate process.
        """
        # This import *must* be here, otherwise it doesn't work on Linux
        from matplotlib import pyplot as plt
        from matplotlib.animation import FuncAnimation
        # KeyboardInterrupt is ignored in order not to keep hanging somewhere...
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        figure = plt.figure()
        animation = FuncAnimation(figure, self.process, interval=200, blit=False)
        plt.show()


class _PyplotUpdater(_PyplotUpdaterBase):

    """Plotting backend. The arguments are the same as by :py:class:`PyplotViewer`."""

    def __init__(self, queue: mp.Queue, style: str = "o", plot_kwargs: dict = None,
                 autoscale: bool = True, title: str = ""):
        super().__init__(queue, title=title)
        self.data = [[], []]
        self.line = None
        self.style = style
        self.plot_kwargs = {} if plot_kwargs is None else plot_kwargs
        if 'color' not in self.plot_kwargs:
            # Matplotlib changes colors all the time by default
            self.plot_kwargs['color'] = 'b'
        self.autoscale = autoscale
        self.commands.update(
            {
                'plot': self.plot,
                'style': self.change_style,
                'clear': self.clear,
                'autoscale': self.set_autoscale,
            }
        )

    def get_artists(self):
        """Get the artists for the drawing."""
        return [] if self.line is None else [self.line]

    def make_line(self):
        """Create the line based on current settings."""
        from matplotlib import pyplot as plt

        self.line = plt.plot(self.data[0], self.data[1], self.style,
                             **self.plot_kwargs)[0]
        self.line.axes.set_title(self.title)

    def clear(self, data):
        """Clear everything from the plot."""
        self.data = [[], []]
        if self.line is not None:
            self.line.axes.clear()
        self.make_line()

    def plot(self, data):
        """Plot *data*, which is an (x, y) tuple."""
        def get_magnitude_and_unit(value):
            if hasattr(value, "magnitude"):
                dimless = value.magnitude
                unit = value.units
            else:
                dimless = value
                unit = None

            return dimless, unit

        x_item, x_units = get_magnitude_and_unit(data[0])
        y_item, y_units = get_magnitude_and_unit(data[1])

        first = len(self.data[0]) == 0
        is_iterable = isinstance(x_item, collections.Iterable)
        if is_iterable:
            self.data = [list(x_item), list(y_item)]
        else:
            self.data[0].append(x_item)
            self.data[1].append(y_item)

        if first:
            self.make_line()
            if not is_iterable:
                # Make sure the limits are set properly for the first time
                self.line.axes.set_xlim(self.data[0][0] - 1e-7, self.data[0][0] + 1e-7)
                self.line.axes.set_ylim(self.data[1][0] - 1e-7, self.data[1][0] + 1e-7)
            if x_units is not None:
                self.line.axes.get_xaxis().set_label_text(str(x_units))
            if y_units is not None:
                self.line.axes.get_yaxis().set_label_text(str(y_units))

        self.line.set_data(*self.data)

        if self.autoscale or first:
            # Draw for the first time or on limit change to update ticks and
            # labels
            self.autoscale_view()

    def change_style(self, style):
        """Change line style to *style*."""
        self.style = style
        if self.line is not None:
            # Just redrawing doesn't work
            self.line.axes.clear()
            self.make_line()

    def set_autoscale(self, autoscale):
        """If *autoscale* is True, the plit is rescaled when needed."""
        self.autoscale = autoscale
        if self.autoscale:
            self.autoscale_view()

    def change_title(self, title):
        self.title = title
        if self.line:
            self.line.axes.set_title(title)

    def autoscale_view(self):
        """Autoscale axes limits."""
        if self.line is not None:
            self.line.axes.relim()
            # For some reason the relim itself doesn't work, so we set the
            # limits to the new values explicitly
            if len(self.data[0]) > 1:
                self.line.axes.set_xlim(min(self.data[0]) - 1e-7, max(self.data[0]) + 1e-7)
                self.line.axes.set_ylim(min(self.data[1]) - 1e-7, max(self.data[1]) + 1e-7)
            self.line.axes.autoscale_view()


class _PyplotImageUpdaterBase(_PyplotUpdaterBase, _ImageUpdaterBase):

    """Common class for various image viewing backends."""

    def __init__(self, queue: mp.Queue, imshow_kwargs: dict, limits: str = 'stream',
                 title: str = "", show_refresh_rate: bool = False):
        _PyplotUpdaterBase.__init__(self, queue, title=title)
        _ImageUpdaterBase.__init__(self)
        self.imshow_kwargs = imshow_kwargs
        self.mpl_image = None
        self.clim = limits
        self.text = None
        self.show_refresh_rate = show_refresh_rate
        self.last_text_time = time.perf_counter()
        self.last_time = time.perf_counter()
        self.commands.update(
            {
                'image': self.process_image,
                'clim': self.update_limits,
                'colormap': self.update_colormap,
                'reset': self.reset,
                'show-fps': self.toggle_show_refresh_rate
            }
        )

    def on_empty(self):
        """Try to process image from a socket."""
        if self._receiver:
            return self.recv_array()
        return False

    def process_image(self, image):
        """Display *image*."""
        if self.mpl_image is not None and self.mpl_image.get_size() != image.shape[:2]:
            self.reset()

        if self.mpl_image:
            # Either removed by shape change or first time drawing
            self.update_all(image)
        else:
            self.make_image(image)

    @abstractmethod
    def make_image(self, image):
        """Setup everything and display *image* for the first time."""
        ...

    def update_all(self, image):
        """Update everything which needs to be updated when new *image* arrives."""
        self.mpl_image.set_data(image)
        self.update_refresh_rate_text()
        if self.clim in ['auto', 'stream']:
            # If the limit is not set to a value we autoscale
            new_lower = float(image.min())
            new_upper = float(image.max())
            if self.limits_changed(new_lower, new_upper):
                self.mpl_image.set_clim(new_lower, new_upper)
            if self.clim == 'stream':
                self.clim = self.mpl_image.get_clim()

    def update_limits(self, clim):
        """Update limits (black and white point)."""
        # Store no matter if there is an image already or not
        self.clim = clim

        if self.mpl_image is None or clim == 'stream':
            return

        if clim in ['auto', 'now']:
            image = self.mpl_image.get_array()
            clim = (image.min(), image.max())

        self.mpl_image.set_clim(clim)

    @abstractmethod
    def update_colormap(self, colormap):
        """Update colormap."""
        ...

    def reset(self, *args):
        """Reset state."""
        if self.mpl_image:
            self.mpl_image.remove()
            self.mpl_image = None
        if self.text:
            self.text.remove()
            self.text = None

    def toggle_show_refresh_rate(self, value):
        """Show refresh rate or not controlled by *value*."""
        self.show_refresh_rate = value

        if self.show_refresh_rate:
            if self.mpl_image:
                self.make_refresh_rate_text()
        else:
            if self.text:
                self.text.remove()
                self.text = None

    def get_artists(self):
        """Needed by matplotlib's FuncAnimation."""
        artists = []
        if self.mpl_image:
            artists.append(self.mpl_image)
        if self.text:
            artists.append(self.text)

        return artists

    def update_refresh_rate_text(self):
        """Update refresh rate text."""
        if not (self.show_refresh_rate and self.text):
            return

        current = time.perf_counter()
        if current - self.last_text_time > 0.5:
            # Don't update FPS text that often to be readable
            fps = 1 / (current - self.last_time)
            self.text.set_text(f'{fps:5.1f} FPS')
            self.last_text_time = current
        self.last_time = current

    def make_refresh_rate_text(self, animated=False):
        """Make text for showing the refresh rate."""
        import matplotlib.pyplot as plt

        if self.text or not self.show_refresh_rate:
            return

        self.text = plt.text(0.5, 0.975, '', alpha=0.5, animated=animated,
                             ha='center', va='center', backgroundcolor='black',
                             color='lightgray', transform=self.mpl_image.axes.transAxes)
        self.text.get_bbox_patch().set_alpha(0.5)

    def limits_changed(self, lower, upper):
        """
        Determine whether the colormap limits changed enough for colorbar
        redrawing.
        """
        if lower >= upper:
            return False
        new_range = upper - lower
        lower_ratio = np.abs(lower - self.mpl_image.get_clim()[0]) / new_range
        upper_ratio = np.abs(upper - self.mpl_image.get_clim()[1]) / new_range

        return lower_ratio > 0.1 or upper_ratio > 0.1

    def change_title(self, title):
        self.title = title
        if self.mpl_image:
            self.mpl_image.axes.set_title(title)


class _PyplotImageUpdater(_PyplotImageUpdaterBase):

    """Image viewing backend."""

    def __init__(self, queue: mp.Queue, imshow_kwargs: dict, limits: str = 'stream',
                 title: str = "", show_refresh_rate: bool = False):
        super().__init__(queue, imshow_kwargs, limits=limits, title=title,
                         show_refresh_rate=show_refresh_rate)
        self.colorbar = None

    def get_artists(self):
        """Get artists to return for matplotlib's animation."""
        artists = super().get_artists()
        if self.colorbar:
            artists.append(self.colorbar)

        return artists

    def update_limits(self, clim):
        super().update_limits(clim)
        if self.mpl_image:
            self.update_colorbar()

    def update_colormap(self, colormap):
        """Update colormap to *colormap*."""
        if self.mpl_image is not None:
            self.mpl_image.set_cmap(colormap)

        # Save for later
        self.imshow_kwargs["cmap"] = colormap

    def update_all(self, image):
        """Update image and colorbar."""
        super().update_all(image)
        self.update_colorbar()

    def reset(self, *args):
        # We need to get rid of the colorbar as well
        self.mpl_image.axes.figure.clear()
        self.mpl_image = None
        self.colorbar = None

    def update_colorbar(self):
        """Update the colorbar (rescale and redraw)."""
        shape = self.mpl_image.get_size()
        if (shape[1] > shape[0] and self.colorbar.orientation == 'vertical'
                or shape[0] >= shape[1] and self.colorbar.orientation == 'horizontal'):
            self.colorbar.remove()
            self.make_colorbar()

    def make_colorbar(self):
        """Make colorbar according to the current colormap."""
        from matplotlib import pyplot as plt

        colormap = self.imshow_kwargs.get("cmap")
        shape = self.mpl_image.get_size()
        orientation = 'horizontal' if shape[1] > shape[0] else 'vertical'
        self.colorbar = plt.colorbar(cmap=colormap, orientation=orientation)

    def make_image(self, image):
        """Create an image with colorbar"""
        from matplotlib import pyplot as plt
        self.mpl_image = plt.imshow(image, **self.imshow_kwargs)
        self.mpl_image.axes.set_title(self.title)
        self.make_refresh_rate_text(animated=False)
        if self.colorbar is None:
            self.make_colorbar()
        self.update_limits(self.clim)


class _SimplePyplotImageUpdater(_PyplotImageUpdaterBase):

    """Simple image viewing backend optimized for speed, no colorbar available."""

    def __init__(self, queue: mp.Queue, imshow_kwargs: dict, limits: str = 'stream',
                 title: str = "", show_refresh_rate: bool = False):
        super().__init__(queue, imshow_kwargs, limits=limits, title=title,
                         show_refresh_rate=show_refresh_rate)
        self.fig = None
        self.axes = None
        self.background = None
        self.closed = True

    def run(self):
        """There is no animation, we handle everything ourselves so just keep getting images from
        the queue.
        """
        # KeyboardInterrupt is ignored in order not to keep hanging somewhere...
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        while True:
            self.process(None)

    def on_empty(self):
        """Let the image window be responsive and run the GUI event loop for a while.

        Note:
        plt.pause makes the window steal focus aggresively (mpl 3.1.2) and after minimizing it pops
        right back up. This keeps happening until user manipulates the image via the toolbar. Doing
        things manually via draw_idle and starting the event loop seems to do the trick, for now...
        """
        # plt.pause(0.01)
        if not super().on_empty() and self.fig:
            self.fig.canvas.draw_idle()
            self.fig.canvas.start_event_loop(0.01)

    def on_close(self, event):
        """Called when the window is closed. Note it and re-open on next image."""
        self.closed = True

    def on_draw(self, event):
        """Called when size is changed and we need to copy the new bbox."""
        if event is not None:
            if event.canvas != self.fig.canvas:
                raise RuntimeError

        self.background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        if self.mpl_image:
            self.axes.draw_artist(self.mpl_image)
        if self.text:
            self.axes.draw_artist(self.text)

    def make_image(self, image):
        """Create a new matplotlib image."""
        import matplotlib.pyplot as plt

        self.mpl_image = self.axes.imshow(image, animated=True, **self.imshow_kwargs)
        if self.clim not in ['auto', 'stream']:
            self.mpl_image.set_clim(self.clim)
        self.make_refresh_rate_text(animated=True)
        # This makes sure axes BBox fits the newly displayed image
        self.axes.relim()
        # In case we were panning/zooming, this will reset the position
        self.axes.autoscale()
        # This will reset toolbar buttons
        self.axes.figure.canvas.toolbar.update()
        plt.show(block=False)
        plt.pause(0.1)
        self.background = self.fig.canvas.copy_from_bbox(self.fig.bbox)

    def update_limits(self, clim):
        super().update_limits(clim)
        if self.mpl_image:
            self.redraw()

    def update_colormap(self, colormap):
        """Update colormap to *colormap*."""
        if self.mpl_image is not None:
            self.mpl_image.set_cmap(colormap)
            self.redraw()

        # Save for after reset
        self.imshow_kwargs["cmap"] = colormap

    def update_all(self, image):
        self.fig.canvas.restore_region(self.background)
        super().update_all(image)
        self.redraw()

    def redraw(self):
        """Redraw scene."""
        self.axes.draw_artist(self.mpl_image)
        if self.text:
            self.axes.draw_artist(self.text)
        self.fig.canvas.blit(self.fig.bbox)
        self.fig.canvas.flush_events()

    def process_image(self, image):
        import matplotlib.pyplot as plt

        if self.closed:
            # Start from scratch after close or first invocation
            self.fig, self.axes = plt.subplots()
            self.mpl_image = None
            self.axes.set_title(self.title)
            self.fig.canvas.mpl_connect('draw_event', self.on_draw)
            self.fig.canvas.mpl_connect('close_event', self.on_close)
            self.closed = False

        super().process_image(image)


class ViewerError(Exception):
    """Viewer errors."""
