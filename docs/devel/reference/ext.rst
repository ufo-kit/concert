Extensions
==========

Concert integrates third-party software in the ``ext`` package. Because the
dependencies of these modules are not listed as Concert dependencies, you have
to make sure, that the appropriate libraries and modules are installed.


UFO Processing
--------------

.. automodule:: concert.ext.ufo
    :members:


.. _viewers:

Viewers
-------

PyQtGraph overlays and mouse events
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``PyQtGraphViewer`` runs its GUI in a separate process. Overlay commands send plain
descriptions to that process, and mouse events travel back through separate queues.
Qt objects stay in the GUI process; event handlers execute in the session process.

For example, inside an async session function::

    from concert.ext.viewers import PyQtGraphViewer

    viewer = await PyQtGraphViewer()
    viewer.set_mouse_events(('click',))
    await viewer.show(image)

    line = viewer.draw_line((10, 20), (100, 20), color='yellow', width=2)
    box = viewer.draw_rectangle((30, 40), (80, 60),
                                color='cyan', fill=(0, 255, 255, 40))
    label = viewer.draw_text('sample', (30, 35), color='white')

    event = await viewer.get_mouse_event(timeout=30)
    viewer.draw_text('clicked here', (event['x'], event['y']), item_id=label)
    viewer.remove_overlay(line)
    viewer.remove_overlay(box)
    viewer.clear_overlays()

Use an existing ``item_id`` to replace an overlay. Lines, rectangles, ellipses, and
plain text are supported. Overlays persist across image updates, volume slices,
and GUI-process restarts; they do not affect image intensities or auto-ranging.
Commands can be queued before showing the first image.

Read the current volume slice from the GUI process, including changes made with
the timeline or during playback::

    await viewer.set_z_region((10, 30, 2))
    await viewer.set_z_index(3)
    index, value = await viewer.get_z_position()  # (3, 16), unless the GUI moved since
    index = await viewer.get_z_index()
    value = await viewer.get_z_value()

``get_z_position()`` returns both values in one atomic snapshot; separate getter
calls can observe different slices during playback. The mapped value is
``start + index * step`` and is ``None`` when no region is set. Both values are
``None`` for a 2D image, before the first image, or when the GUI process is stopped.
Queries do not start the GUI. They accept a ``timeout`` in seconds (default: 5)
and raise ``TimeoutError`` if the running GUI does not respond in time.

Viewer state and settings are Concert parameters, accessible through ``viewer[name]``
or the usual ``get_*``/``set_*`` methods. Outside async code, property access is also
available, for example ``viewer.z_index`` or ``viewer.overlay_width = 2 * q.px``.

======================= ===================== =====================================
Parameter               Type / units          Meaning
======================= ===================== =====================================
``z_index``             Parameter             Read/write current slice index
``z_value``             Parameter, read-only  Scan value, preserving region units
``z_position``          Parameter, read-only  Atomic ``(index, value)`` snapshot
``z_region``            Parameter             ``(start, stop, step)`` or ``None``
``mouse_event_types``   Parameter             Enabled mouse-event names
``mouse_move_interval`` Quantity, seconds     Motion throttle interval
``playback_rate``       Quantity, Hz          Configured rate; zero stops playback
``query_timeout``       Quantity, seconds     Default GUI query timeout
``overlay_color``       Parameter             Default drawing color
``overlay_width``       Quantity, pixels      Default pen width in screen pixels
``text_font_size``      Parameter             Default font size in points
======================= ===================== =====================================

For example::

    from concert.quantities import q

    await viewer.set_mouse_event_types(('click', 'drag'))
    await viewer.set_mouse_move_interval(50 * q.ms)
    await viewer.set_query_timeout(2 * q.s)
    await viewer.set_overlay_width(2 * q.px)
    await viewer.set_overlay_color('yellow')
    await viewer.set_z_region((10 * q.mm, 30 * q.mm, 2 * q.mm))
    await viewer.set_z_index(3)
    index, value = await viewer['z_position'].get()  # (3, 16 * q.mm)
    viewer.draw_line((10, 20) * q.px, (100, 20) * q.px)
    await viewer.set_playback_rate(15 * q.Hz)
    await viewer.play()  # Uses the configured playback_rate

``z_region`` accepts either plain numbers or three compatible quantities; mixed
unitless/unitful entries are rejected. Because the scanned dimension can vary,
``z_value`` is a Parameter rather than a Quantity with a fixed unit. Drawing methods
accept plain pixel coordinates or pixel quantities, and method timeouts accept plain
seconds or time quantities. The ``playback_rate`` getter reports the session-configured
rate, not changes to play/pause made with GUI controls. Drawing defaults affect new
or replaced overlays, not existing ones. ``set_z_region`` is now async and should be
awaited in async code.

Coordinates are fractional pixels of the displayed image, with ``(0, 0)`` at the
top-left, x increasing to the right and y increasing downwards. With downsampling,
these are coordinates in the downsampled image, not the original array.

For continuous event handling, run a consumer task in the parent process::

    async def handle_mouse(viewer):
        async for event in viewer.mouse_events():
            print(event['type'], event['x'], event['y'], event['z'])

    import asyncio

    viewer.set_mouse_events(('click', 'drag', 'release'))
    task = asyncio.create_task(handle_mouse(viewer))
    # Later:
    task.cancel()
    viewer.set_mouse_events(())

Available event types are ``move``, ``drag``, ``press``, ``release``, ``click``, and
``double-click``. Events include the current slice index (``None`` for 2D), button
name, held buttons, keyboard modifiers, and a monotonic timestamp. A click is
reported when PyQtGraph recognizes a click rather than a drag. Events outside the
image are ignored. Observing events does not disable normal zoom/pan interactions.

Forwarding is disabled by default. Motion events are throttled (default: one per
50 milliseconds) and use a single-entry queue. Button events use a separate
128-entry queue and take priority on receipt. When either queue is full, events
are dropped rather than blocking the GUI; this is not a lossless input log.
Use one consumer per viewer. Disabling forwarding does not discard queued events.
Cancelling an event consumer does not leave a blocking queue reader behind.

.. automodule:: concert.ext.viewers
    :members:
