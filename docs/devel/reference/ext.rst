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
