import asyncio
import multiprocessing as mp
import os
from queue import Empty, Queue
from unittest.mock import Mock, patch

import numpy as np
import pytest

from concert.ext.viewers import PyplotImageViewer, PyQtGraphViewer, _PyQtGraphUpdater
from concert.tests import TestCase
from concert.quantities import q
from concert.base import QuantityValue, WriteAccessError, UnitError


async def _get_queue_item(queue, timeout=5):
    """Wait for feeder-thread delivery without blocking the test's asyncio loop."""
    async def receive():
        while True:
            try:
                return queue.get_nowait()
            except Empty:
                await asyncio.sleep(0.01)

    return await asyncio.wait_for(receive(), timeout=timeout)


def _import_pyqtgraph():
    # pytest 9 no longer skips ImportError from inside an installed optional package
    # unless explicitly requested. Catch it here for compatibility with older pytest too.
    try:
        import pyqtgraph
    except ImportError as exc:
        pytest.skip(f'PyQtGraph and a working Qt binding are required: {exc}')
    return pyqtgraph


class TestViewerCommands(TestCase):
    async def asyncSetUp(self):
        self.viewer = await PyQtGraphViewer()

    async def asyncTearDown(self):
        for queue in (self.viewer._queue, self.viewer._mouse_queue,
                      self.viewer._mouse_motion_queue, self.viewer._z_reply_queue):
            queue.close()

    async def test_overlay_commands_and_restart_state(self):
        viewer = self.viewer
        line = viewer.draw_line((1, 2), (3, 4))
        rectangle = viewer.draw_rectangle((5, 6), (7, 8), fill=(255, 0, 0, 50))
        ellipse = viewer.draw_ellipse((0, 0), (2, 3))
        text = viewer.draw_text('sample', (4, 5), anchor=(0.5, 0.5))
        self.assertEqual(len({line, rectangle, ellipse, text}), 4)
        self.assertEqual(viewer.draw_line((2, 3), (4, 5), item_id=line), line)
        viewer.remove_overlay(rectangle)
        updater = viewer._make_updater()
        self.assertEqual(set(updater._overlay_specs), {line, ellipse, text})
        # Commands contain only serializable descriptions, never Qt objects.
        command, (item_id, spec) = viewer._queue.get(timeout=1)
        self.assertEqual(command, 'draw-overlay')
        self.assertEqual(item_id, line)
        self.assertEqual(spec['geometry'], ((1., 2.), (3., 4.)))
        viewer.clear_overlays()
        self.assertEqual(viewer._make_updater()._overlay_specs, {})
        self.assertIsNone(viewer._proc)

    async def test_validation_before_queueing(self):
        for call in (
                lambda: self.viewer.draw_line((np.nan, 0), (1, 1)),
                lambda: self.viewer.draw_rectangle((0, 0), (-1, 3)),
                lambda: self.viewer.draw_line((0, 0), (1, 1), color=object()),
                lambda: self.viewer.draw_line((0, 0), (1, 1), width=0),
                lambda: self.viewer.draw_text('a', (0, 0), font_size=-1),
                lambda: self.viewer.draw_text(object(), (0, 0)),
                lambda: self.viewer.set_mouse_events(['unknown']),
                lambda: self.viewer.set_mouse_events(move_interval=-1)):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(self.viewer._overlays, {})

    async def test_volume_downsampling_preserves_slices(self):
        await self.viewer.set_downsampling(2)
        volume = np.arange(5 * 6 * 8).reshape(5, 6, 8)
        self.viewer._show(volume)
        command, image = await _get_queue_item(self.viewer._queue)
        self.assertEqual(command, 'image')
        np.testing.assert_array_equal(image, volume[:, ::2, ::2])

    async def test_show_reco_scan_forces_volume_after_title(self):
        volume = np.arange(2 * 3 * 4).reshape(2, 3, 4)
        region = (0., 2., 1.)

        class Reconstruction:
            async def get_volume(self):
                return volume

            async def get_region(self):
                return region

            async def get_z_parameter(self):
                return 'z'

        # Simulate a running viewer: the title command makes the queue nonempty,
        # but the reconstruction image must not be treated as a droppable frame.
        self.viewer._proc = Mock()
        self.viewer._proc.is_alive.return_value = True
        await self.viewer.show_reco_scan(Reconstruction())

        command, title = await _get_queue_item(self.viewer._queue)
        self.assertEqual((command, title), ('title', 'z'))
        command, image = await _get_queue_item(self.viewer._queue)
        self.assertEqual(command, 'image')
        np.testing.assert_array_equal(image, volume)
        command, queued_region = await _get_queue_item(self.viewer._queue)
        self.assertEqual((command, queued_region), ('z-region', region))

    async def test_color_image_downsampling_preserves_channels(self):
        viewer = await PyplotImageViewer(downsampling=2)
        try:
            for channels in (3, 4):
                image = np.arange(5 * 7 * channels).reshape(5, 7, channels)
                viewer._show(image)
                command, downsampled = await _get_queue_item(viewer._queue)
                self.assertEqual(command, 'image')
                np.testing.assert_array_equal(downsampled, image[::2, ::2, :])
        finally:
            viewer._queue.close()

    async def test_mouse_event_receive_timeout_and_cancellation(self):
        self.viewer.set_mouse_events(('press', 'click', 'move'))
        updater = self.viewer._make_updater()
        self.assertEqual(updater.mouse_event_types, ('press', 'click', 'move'))
        event = dict(type='click', x=1., y=2., z=None)
        self.viewer._mouse_queue.put(event)
        self.assertEqual(await self.viewer.get_mouse_event(timeout=1), event)
        with self.assertRaises(TimeoutError):
            await self.viewer.get_mouse_event(timeout=0.02)
        task = self.viewer.get_mouse_event()
        await asyncio.sleep(0.02)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.viewer._mouse_queue.put(event)
        async for received in self.viewer.mouse_events():
            self.assertEqual(received, event)
            break

    async def test_z_getters_and_correlated_replies(self):
        self.assertEqual(await self.viewer.get_z_position(), (None, None))
        self.assertIsNone(await self.viewer.get_z_index())
        self.assertIsNone(await self.viewer.get_z_value())
        self.viewer._proc = Mock()
        self.viewer._proc.is_alive.return_value = True
        self.viewer._z_reply_queue.put(('stale-request', (-1, -1)))

        async def respond():
            for position in ((3, 16.), (4, 18.), (5, 20.)):
                command, request_id = await _get_queue_item(self.viewer._queue)
                self.assertEqual(command, 'get-z-position')
                self.viewer._z_reply_queue.put((request_id, position))

        responder = asyncio.create_task(respond())
        try:
            self.assertEqual(await self.viewer.get_z_position(), (3, 16.))
            self.assertEqual(await self.viewer.get_z_index(), 4)
            self.assertEqual(await self.viewer.get_z_value(), 20.)
            await responder
        finally:
            responder.cancel()
            await asyncio.gather(responder, return_exceptions=True)

    async def test_z_query_timeout_cancellation_and_concurrency(self):
        self.viewer._proc = Mock()
        self.viewer._proc.is_alive.return_value = True
        with self.assertRaises(TimeoutError):
            await self.viewer.get_z_position(timeout=0.02)
        old_command, old_id = await _get_queue_item(self.viewer._queue)
        self.assertEqual(old_command, 'get-z-position')
        task = self.viewer.get_z_position()
        # Synchronize on the actual request, not a sleep that assumes CI scheduling speed.
        await _get_queue_item(self.viewer._queue)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.viewer._z_reply_queue.put((old_id, (-1, -1)))

        async def respond():
            for index in (1, 2):
                _command, request_id = await _get_queue_item(self.viewer._queue)
                self.viewer._z_reply_queue.put((request_id, (index, index * 10)))

        responder = asyncio.create_task(respond())
        try:
            positions = await asyncio.gather(self.viewer.get_z_position(),
                                             self.viewer.get_z_position())
            self.assertEqual(positions, [(1, 10), (2, 20)])
            await responder
        finally:
            responder.cancel()
            await asyncio.gather(responder, return_exceptions=True)

    async def test_python310_timeout_is_normalized(self):
        self.viewer._proc = Mock()
        self.viewer._proc.is_alive.return_value = True

        class LegacyAsyncioTimeoutError(Exception):
            pass

        async def wait_for_timeout(coroutine, timeout):
            coroutine.close()
            raise LegacyAsyncioTimeoutError()

        with patch('concert.ext.viewers.asyncio.TimeoutError', LegacyAsyncioTimeoutError), \
                patch('concert.ext.viewers.asyncio.wait_for', wait_for_timeout):
            with self.assertRaises(TimeoutError):
                await self.viewer.get_z_position()

    async def test_concert_parameters_and_quantity_units(self):
        viewer = self.viewer
        names = {param.name for param in viewer}
        self.assertTrue({'z_index', 'z_value', 'z_position', 'z_region', 'mouse_event_types',
                         'mouse_move_interval', 'playback_rate', 'query_timeout',
                         'overlay_color', 'overlay_width', 'text_font_size'} <= names)
        self.assertIsInstance(viewer['mouse_move_interval'], QuantityValue)
        await viewer.set_mouse_move_interval(25 * q.ms)
        self.assertEqual(await viewer.get_mouse_move_interval(), 0.025 * q.s)
        await viewer.set_mouse_event_types(('click', 'drag'))
        self.assertEqual(await viewer.get_mouse_event_types(), ('click', 'drag'))
        await viewer.set_query_timeout(500 * q.ms)
        self.assertEqual(await viewer.get_query_timeout(), 0.5 * q.s)
        await viewer.set_playback_rate(10 * q.Hz)
        self.assertEqual(await viewer.get_playback_rate(), 10 * q.Hz)
        await viewer.play()
        self.assertEqual(await viewer.get_playback_rate(), 10 * q.Hz)
        await viewer.set_overlay_color('yellow')
        await viewer.set_overlay_width(3 * q.px)
        await viewer.set_text_font_size(16)
        line = viewer.draw_line((1, 2) * q.px, (3 * q.px, 4 * q.px))
        self.assertEqual(viewer._overlays[line]['width'], 3)
        self.assertEqual(viewer._overlays[line]['color'], 'yellow')
        text = viewer.draw_text('label', (2, 3) * q.px)
        self.assertEqual(viewer._overlays[text]['geometry'][2], 16)
        await viewer.set_z_region((1 * q.mm, 0.01 * q.m, 500 * q.um))
        self.assertEqual(await viewer.get_z_region(), (1 * q.mm, 10 * q.mm, 0.5 * q.mm))
        self.assertEqual(viewer._make_updater().z_region, await viewer.get_z_region())
        self.assertEqual(await viewer['z_position'].get(), (None, None))
        for name in ('z_value', 'z_position'):
            with self.assertRaises(WriteAccessError):
                await viewer[name].set(1)
        with self.assertRaises(UnitError):
            await viewer.set_mouse_move_interval(1 * q.mm)
        with self.assertRaises(ValueError):
            await viewer.set_z_index(-1)
        with self.assertRaises(ValueError):
            await viewer.set_z_region((0, 10, 0))
        with self.assertRaises(ValueError):
            await viewer.set_z_region((0 * q.mm, 10, 1))


@pytest.fixture
def updater(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pg = _import_pyqtgraph()
    try:
        app = pg.mkQApp()
    except ImportError:
        pytest.skip('No Qt binding installed')
    pg.setConfigOptions(imageAxisOrder='row-major')
    backend = _PyQtGraphUpdater(Queue(), mouse_queue=Queue(maxsize=4),
                               mouse_motion_queue=Queue(maxsize=1),
                               mouse_event_types=tuple(PyQtGraphViewer._MOUSE_EVENTS))
    backend.proces_image(np.arange(100).reshape(10, 10))
    app.processEvents()
    yield backend
    backend.view.close()
    backend.view.deleteLater()
    from pyqtgraph.Qt import QtCore
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    app.processEvents()


def overlay_spec(kind, geometry):
    return dict(kind=kind, geometry=geometry, color='red', width=2, fill=None)


def test_overlay_lifecycle(updater):
    from pyqtgraph.Qt import QtCore

    specs = {
        'line': overlay_spec('line', ((1, 2), (3, 4))),
        'rectangle': overlay_spec('rectangle', ((2, 3), (4, 5))),
        'ellipse': overlay_spec('ellipse', ((0, 1), (2, 3))),
        'text': overlay_spec('text', ('hello', (3, 4), 12, (0, 0))),
    }
    for key, spec in specs.items():
        updater.commands['draw-overlay']((key, spec))
        item = updater._overlay_items[key]
        assert item.parentItem() is updater.view.imageItem
        assert item.acceptedMouseButtons() == QtCore.Qt.MouseButton.NoButton
    old_line = updater._overlay_items['line']
    updater.draw_overlay(('line', overlay_spec('line', ((5, 6), (7, 8)))))
    assert old_line.scene() is None
    assert len(updater._overlay_items) == 4
    updater.proces_image(np.zeros((3, 10, 10)))
    updater.set_z_index(2)
    assert len(updater._overlay_items) == 4
    updater.remove_overlay('rectangle')
    updater.remove_overlay('missing')
    updater.clear_overlays()
    assert not updater._overlay_items
    assert not updater._overlay_specs
    assert updater.view.image is not None


def test_z_position_tracks_timeline_and_region(updater):
    updater.z_reply_queue = Queue(maxsize=1)
    assert updater._z_position() == (None, None)
    updater.proces_image(np.zeros((4, 10, 10)))
    updater.set_z_index(2)
    assert updater._z_position() == (2, None)
    updater.set_z_region((10., 18., 2.))
    updater.get_z_position('request')
    assert updater.z_reply_queue.get_nowait() == ('request', (2, 14.))
    # Changing the actual timeline, not the parent setter, must change the query result.
    updater.view.timeLine.setValue(3)
    assert updater._z_position() == (3, 16.)
    updater.set_z_region((20., 12., -2.))
    assert updater._z_position() == (3, 14.)
    updater.set_z_region((10 * q.mm, 18 * q.mm, 2 * q.mm))
    assert updater._z_position() == (3, 16 * q.mm)
    updater.set_z_region(None)
    assert updater._z_position() == (3, None)
    updater.get_z_position('first')
    updater.get_z_position('full')  # Never block if a cancelled consumer left the queue full.
    updater.proces_image(np.zeros((10, 10)))
    assert updater._z_position() == (None, None)
    backend = _PyQtGraphUpdater(Queue())
    assert backend._z_position() == (None, None)


def test_rgb_title_shows_channels_without_volume_position(updater):
    updater.title = 'RGB'
    updater.proces_image(np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8))
    updater._last_mouse_position = (1, 0)
    updater._update_title()
    title = updater.view.view.titleLabel.text
    assert 'RGB x=1 y=0 [4, 5, 6]' in title
    assert 'z=' not in title


def test_overlays_queued_before_image(updater):
    backend = _PyQtGraphUpdater(Queue())
    spec = overlay_spec('line', ((1, 2), (3, 4)))
    backend.draw_overlay(('line', spec))
    backend.draw_overlay(('removed', spec))
    backend.remove_overlay('removed')
    try:
        backend.proces_image(np.zeros((10, 10)))
        assert set(backend._overlay_items) == {'line'}
    finally:
        backend.view.close()
        backend.view.deleteLater()
        from pyqtgraph.Qt import QtCore
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_colormap_queued_before_image(updater):
    backend = _PyQtGraphUpdater(Queue())
    backend.set_colormap('viridis')
    assert backend.colormap == 'viridis'
    try:
        with patch.object(backend, 'set_colormap', wraps=backend.set_colormap) as set_colormap:
            backend.proces_image(np.zeros((10, 10)))
        set_colormap.assert_called_once_with('viridis')
    finally:
        backend.view.close()
        backend.view.deleteLater()
        from pyqtgraph.Qt import QtCore
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_mouse_payload_and_backpressure(updater):
    from pyqtgraph.Qt import QtCore

    qt = QtCore.Qt
    position = updater.view.imageItem.mapToScene(QtCore.QPointF(2.25, 3.5))
    updater._send_mouse_event('click', position, qt.MouseButton.LeftButton,
                             qt.MouseButton.LeftButton, qt.KeyboardModifier.ShiftModifier)
    event = updater.mouse_queue.get_nowait()
    assert event['type'] == 'click'
    assert event['x'] == pytest.approx(2.25)
    assert event['y'] == pytest.approx(3.5)
    assert event['z'] is None
    assert event['button'] == 'left'
    assert event['buttons'] == ('left',)
    assert event['modifiers'] == ('shift',)
    updater.proces_image(np.zeros((3, 10, 10)))
    updater.set_z_index(2)
    args = (position, qt.MouseButton.NoButton, qt.MouseButton.NoButton,
            qt.KeyboardModifier.NoModifier)
    with patch('concert.ext.viewers.time.monotonic', side_effect=[1., 1.01, 1.1]):
        updater._send_mouse_event('move', *args)
        updater._send_mouse_event('move', *args)
        updater._send_mouse_event('move', *args)  # Full queue must not block.
    assert updater.mouse_motion_queue.get_nowait()['z'] == 2
    with pytest.raises(Empty):
        updater.mouse_motion_queue.get_nowait()
    outside = updater.view.imageItem.mapToScene(QtCore.QPointF(-1, 3))
    updater._send_mouse_event('click', outside, *args[1:])
    with pytest.raises(Empty):
        updater.mouse_queue.get_nowait()
    updater.set_mouse_events(((), 0.05))
    updater._send_mouse_event('click', *args)
    assert updater.mouse_queue.empty()


def test_scene_mouse_filter_does_not_consume_events(updater):
    from pyqtgraph.Qt import QtCore, QtWidgets

    qt = QtCore.Qt
    position = updater.view.imageItem.mapToScene(QtCore.QPointF(2, 3))
    for event_type, kind, buttons in (
            (QtCore.QEvent.Type.GraphicsSceneMousePress, 'press', qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.GraphicsSceneMouseMove, 'drag', qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.GraphicsSceneMouseRelease, 'release', qt.MouseButton.NoButton),
            (QtCore.QEvent.Type.GraphicsSceneMouseDoubleClick, 'double-click',
             qt.MouseButton.LeftButton)):
        event = QtWidgets.QGraphicsSceneMouseEvent(event_type)
        event.setScenePos(position)
        event.setButton(qt.MouseButton.LeftButton)
        event.setButtons(buttons)
        assert updater._mouse_filter.eventFilter(updater.view.scene, event) is False
        queue = updater.mouse_motion_queue if kind == 'drag' else updater.mouse_queue
        assert queue.get_nowait()['type'] == kind


def test_real_mouse_click_through_scene(updater):
    from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

    updater.view.view.autoRange()
    QtWidgets.QApplication.processEvents()
    graphics_view = updater.view.ui.graphicsView
    scene_position = updater.view.imageItem.mapToScene(QtCore.QPointF(4, 5))
    position = graphics_view.mapFromScene(scene_position)
    # A passive overlay must not steal the click from the image/view box.
    updater.draw_overlay(('box', overlay_spec('rectangle', ((0, 0), (10, 10)))))
    QtTest.QTest.mouseClick(graphics_view.viewport(), QtCore.Qt.MouseButton.LeftButton,
                           QtCore.Qt.KeyboardModifier.ControlModifier, position)
    QtWidgets.QApplication.processEvents()
    events = []
    while not updater.mouse_queue.empty():
        events.append(updater.mouse_queue.get_nowait())
    assert [event['type'] for event in events] == ['press', 'release', 'click']
    assert events[-1]['button'] == 'left'
    assert events[-1]['modifiers'] == ('control',)
    assert events[-1]['x'] == pytest.approx(4, abs=0.1)
    assert events[-1]['y'] == pytest.approx(5, abs=0.1)


def _spawn_mouse_sender(queue, motion_queue, z_queue):
    # Exercise actual Qt objects and coordinate conversion inside a spawned GUI process.
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    app = pg.mkQApp()
    pg.setConfigOptions(imageAxisOrder='row-major')
    backend = _PyQtGraphUpdater(Queue(), mouse_queue=queue, mouse_motion_queue=motion_queue,
                               mouse_event_types=('click',), z_reply_queue=z_queue)
    backend.draw_overlay(('line', overlay_spec('line', ((0, 0), (2, 3)))))
    backend.proces_image(np.zeros((3, 10, 10)))
    backend.set_z_index(1)
    backend.set_z_region((10 * q.mm, 16 * q.mm, 2 * q.mm))
    backend.get_z_position('spawn-request')
    assert 'line' in backend._overlay_items
    position = backend.view.imageItem.mapToScene(QtCore.QPointF(2, 3))
    backend._send_mouse_event('click', position, QtCore.Qt.MouseButton.LeftButton,
                             QtCore.Qt.MouseButton.NoButton,
                             QtCore.Qt.KeyboardModifier.NoModifier)
    backend.remove_overlay('line')
    assert not backend._overlay_items
    backend.view.close()
    backend.view.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    app.processEvents()


def test_spawn_return_channel():
    _import_pyqtgraph()
    ctx = mp.get_context('spawn')
    queue, motion_queue, z_queue = ctx.Queue(), ctx.Queue(maxsize=1), ctx.Queue()
    process = ctx.Process(target=_spawn_mouse_sender, args=(queue, motion_queue, z_queue))
    try:
        process.start()
        event = queue.get(timeout=10)
        assert event['type'] == 'click'
        assert event['x'] == pytest.approx(2.)
        assert event['y'] == pytest.approx(3.)
        assert event['z'] == 1
        assert z_queue.get(timeout=10) == ('spawn-request', (1, 12 * q.mm))
        process.join(timeout=10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        queue.close()
        motion_queue.close()
        z_queue.close()
