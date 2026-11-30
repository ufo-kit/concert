import asyncio
import multiprocessing as mp
import os
from queue import Empty, Queue
from unittest.mock import patch

import numpy as np
import pytest

from concert.ext.viewers import PyQtGraphViewer, _PyQtGraphUpdater
from concert.tests import TestCase


class TestViewerCommands(TestCase):
    async def asyncSetUp(self):
        self.viewer = await PyQtGraphViewer()

    async def asyncTearDown(self):
        for queue in (self.viewer._queue, self.viewer._mouse_queue,
                      self.viewer._mouse_motion_queue):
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


@pytest.fixture
def updater(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pg = pytest.importorskip('pyqtgraph')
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


def _spawn_mouse_sender(queue, motion_queue):
    # Exercise actual Qt objects and coordinate conversion inside a spawned GUI process.
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    app = pg.mkQApp()
    pg.setConfigOptions(imageAxisOrder='row-major')
    backend = _PyQtGraphUpdater(Queue(), mouse_queue=queue, mouse_motion_queue=motion_queue,
                               mouse_event_types=('click',))
    backend.draw_overlay(('line', overlay_spec('line', ((0, 0), (2, 3)))))
    backend.proces_image(np.zeros((3, 10, 10)))
    backend.set_z_index(1)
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
    pytest.importorskip('pyqtgraph')
    ctx = mp.get_context('spawn')
    queue, motion_queue = ctx.Queue(), ctx.Queue(maxsize=1)
    process = ctx.Process(target=_spawn_mouse_sender, args=(queue, motion_queue))
    try:
        process.start()
        event = queue.get(timeout=10)
        assert event['type'] == 'click'
        assert event['x'] == pytest.approx(2.)
        assert event['y'] == pytest.approx(3.)
        assert event['z'] == 1
        process.join(timeout=10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        queue.close()
        motion_queue.close()
