"""Add-ons for acquisitions are standalone extensions which can be applied to them. They operate on
the acquired data, e.g. write images to disk, do tomographic reconstruction etc.
"""
import logging
from abc import abstractmethod

import numpy as np

from concert.base import Parameterizable, Parameter, Quantity, Selection
from concert.experiments.base import Consumer as AcquisitionConsumer
from concert.coroutines.base import background
from concert.quantities import q

LOG = logging.getLogger(__name__)


class Addon(Parameterizable):
    """A base addon class. An addon can be attached, i.e. its functionality is applied to the
    specified *acquisitions* and detached.

    .. py:attribute:: acquisitions

    A list of :class:`~concert.experiments.base._Acquisition` objects. The addon attaches itself on
    construction.

    """

    async def __ainit__(self, *, experiment, acquisitions=None, **kwargs):
        self.experiment = experiment
        self._consumers = set([])
        if acquisitions is not None:
            await self.attach(acquisitions)
        else:
            await self.attach(experiment.acquisitions)
        await super().__ainit__(**kwargs)

    @background
    async def attach(self, acquisitions):
        """Attach the addon to *acquisitions*."""
        unattached = set(acquisitions)
        for acq in acquisitions:
            for consumer in self._consumers:
                if acq.contains(consumer):
                    unattached.remove(acq)

        consumers = self._make_consumers(unattached)

        for acq, consumer in consumers.items():
            acq.add_consumer(consumer)
            self._consumers.add(consumer)

        await self._setup()

    @background
    async def detach(self, acquisitions):
        """Detach the addon from *acquisitions*."""
        for acq in acquisitions:
            to_remove = set([])
            for consumer in self._consumers:
                if acq.contains(consumer):
                    acq.remove_consumer(consumer)
                    to_remove.add(consumer)
            self._consumers -= to_remove

        await self._teardown()

    async def _setup(self):
        pass

    async def _teardown(self):
        pass

    def _make_consumers(self, acquisitions):
        """
        Create consumers and store them in a dictionary in form {acquisition: consumer, ...}. Do not
        add the consumers to acquisitions, that is taken care of in :meth:`attach`.
        """
        raise NotImplementedError


class Benchmarker(Addon):
    """An addon which counts the time of acquisition duration.

    .. py:attribute:: acquisitions

    a list of :class:`~concert.experiments.base.Acquisition` objects

    """

    async def __ainit__(self, *, experiment, acquisitions=None, **kwargs):
        await super().__ainit__(experiment=experiment, acquisitions=acquisitions, **kwargs)

    def _make_consumers(self, acquisitions):
        consumers = {}

        for acq in acquisitions:
            consumers[acq] = AcquisitionConsumer(
                self.start_timer,
                corofunc_args=(acq.name,),
                addon=self if self.start_timer.remote else None
            )

        return consumers

    async def start_timer(self, *args, **kwargs):
        """Start timer."""
        raise NotImplementedError

    async def get_duration(self, acquisition):
        """Return duration."""
        return await self._get_duration(acquisition.name)

    async def _get_duration(self, acquisition_name):
        raise NotImplementedError


class ImageWriter(Addon):
    """An addon which writes images to disk.

    .. py:attribute:: acquisitions

    a list of :class:`~concert.experiments.base.Acquisition` objects

    .. py:attribute:: walker

    A :class:`~concert.storage.Walker` instance
    """

    async def __ainit__(self, *, experiment, acquisitions=None, **kwargs):
        self.walker = experiment.walker
        await super().__ainit__(experiment=experiment, acquisitions=acquisitions, **kwargs)

    def _make_consumers(self, acquisitions):
        """Attach all acquisitions."""
        consumers = {}

        def prepare_wrapper(acquisition):
            async def prepare_and_write(*args):
                # Make sure the directory exists
                async with self.walker:
                    try:
                        await self.walker.descend(acquisition.name)
                        # Even though acquisition name is fixed, we don't know where in the file
                        # system we are, so this must be determined dynamically when the writing
                        # is about to start
                        if self.write_sequence.remote:
                            coro = self.write_sequence(acquisition.name)
                        else:
                            coro = self.write_sequence(acquisition.name, producer=args[0])
                    finally:
                        await self.walker.ascend()

                await coro

            return prepare_and_write

        addon = self if self.write_sequence.remote else None
        for acq in acquisitions:
            consumers[acq] = AcquisitionConsumer(prepare_wrapper(acq), addon=addon)
            consumers[acq].corofunc.remote = self.write_sequence.remote

        return consumers

    def write_sequence(self, name, producer=None):
        """Organize image writing to subdirectory *name* and return a coroutine which does the
        actual writing. This function is called inside the context manager of the walker and thus
        guarantees the correct base path of the experiment but also `async with self.walker' is not
        allowed here because it would block.
        """
        raise NotImplementedError


class Consumer(Addon):
    """An addon which applies a specific coroutine-based consumer to acquisitions.

    .. py:attribute:: acquisitions

    a list of :class:`~concert.experiments.base.Acquisition` objects

    """

    async def __ainit__(self, *, consumer, experiment, acquisitions=None, **kwargs):
        await super().__ainit__(experiment=experiment, acquisitions=acquisitions, **kwargs)
        self._consumer = consumer

    def _make_consumers(self, acquisitions):
        consumers = {}

        addon = self if self.consume.remote else None
        for acq in acquisitions:
            consumers[acq] = AcquisitionConsumer(self.consume, addon=addon)

        return consumers

    def consume(self, *args, **kwargs):
        """Consume the incoming data stream."""
        raise NotImplementedError


class LiveView(Addon):
    """An addon which applies a specific coroutine-based consumer to acquisitions.

    .. py:attribute:: acquisitions

    a list of :class:`~concert.experiments.base.Acquisition` objects

    """

    async def __ainit__(self, *, viewer, experiment, acquisitions=None, **kwargs):
        await super().__ainit__(experiment=experiment, acquisitions=acquisitions, **kwargs)
        self._viewer = viewer

    def _make_consumers(self, acquisitions):
        consumers = {}

        addon = self if self.consume.remote else None
        for acq in acquisitions:
            consumers[acq] = AcquisitionConsumer(self.consume, addon=addon)

        return consumers

    def consume(self, *args, **kwargs):
        """Consume the incoming data stream."""
        raise NotImplementedError


class Accumulator(Addon):
    """An addon which accumulates data.

    .. py:attribute:: acquisitions

    a list of :class:`~concert.experiments.base.Acquisition` objects

    .. py:attribute:: shapes

    a list of shapes for different acquisitions

    .. py:attribute:: dtype

    the numpy data type
    """

    async def __ainit__(self, *, experiment, acquisitions=None, shapes=None, dtype=None, **kwargs):
        self._shapes = shapes
        self._dtype = dtype
        await super().__ainit__(experiment=experiment, acquisitions=acquisitions, **kwargs)

    def _make_consumers(self, acquisitions):
        shapes = (None,) * len(acquisitions) if self._shapes is None else self._shapes
        consumers = {}

        addon = self if self.accumulate.remote else None
        for i, acq in enumerate(acquisitions):
            consumers[acq] = AcquisitionConsumer(
                self.accumulate,
                corofunc_args=(acq.name,),
                corofunc_kwargs={'shape': shapes[i], 'dtype': self._dtype},
                addon=addon
            )

        return consumers

    async def accumulate(self, *args, **kwargs):
        """Accumulate items from the incoming stream."""
        raise NotImplementedError

    async def get_items(self, acquisition):
        """Return items."""
        return await self._get_items(acquisition.name)

    async def _get_items(self, acquisition_name):
        raise NotImplementedError


class OnlineReconstruction(Addon):
    """Reconstruct acquired projections online."""
    UNITS = {
        'source_position_y': q.px,
        'detector_position_y': q.px,
        'center_position_x': q.px,
        'center_position_z': q.px,
        'axis_angle_x': q.rad,
        'energy': q.keV,
        'propagation_distance': q.m,
        'pixel_size': q.m,
        'retrieval_padded_width': q.px,
        'retrieval_padded_height': q.px,
        'projection_margin': q.px,
        'x_region': q.px,
        'y_region': q.px,
        'z': q.px,
        'source_position_x': q.px,
        'source_position_z': q.px,
        'detector_position_x': q.px,
        'detector_position_z': q.px,
        'detector_angle_x': q.rad,
        'detector_angle_y': q.rad,
        'detector_angle_z': q.rad,
        'axis_angle_y': q.rad,
        'axis_angle_z': q.rad,
        'volume_angle_x': q.rad,
        'volume_angle_y': q.rad,
        'volume_angle_z': q.rad,
        'overall_angle': q.rad,
        'y': q.px,
        'height': q.px,
        'width': q.px,
    }

    slice_directory = Parameter()

    async def __ainit__(self, *, proxy, experiment, acquisitions=None, do_normalization=True, average_normalization=True,
                        slice_directory='online-slices', viewer=None, **kwargs):
        self._proxy = proxy
        self._do_normalization = do_normalization
        self.walker = experiment.walker
        self._slice_directory = None
        self.viewer = viewer
        await super().__ainit__(experiment=experiment, acquisitions=acquisitions, **kwargs)
        await self.set_slice_directory(slice_directory)
        await self.register_args()

    def _make_consumers(self, acquisitions):
        consumers = {}

        addon = self if self.reconstruct.remote else None
        if self._do_normalization:
            consumers[get_acq_by_name(acquisitions, 'darks')] = AcquisitionConsumer(
                self.update_darks,
                addon=addon
            )
            consumers[get_acq_by_name(acquisitions, 'flats')] = AcquisitionConsumer(
                self.update_flats,
                addon=addon
            )

        consumers[get_acq_by_name(acquisitions, 'radios')] = AcquisitionConsumer(
            self.reconstruct,
            addon=addon
        )

        return consumers

    async def get_slice(self, x=None, y=None, z=None):
        """Return slice."""
        if len(await self.get_volume_shape()) != 3:
            raise RuntimeError(
                "slices are accessible only when volume is reconstructed "
                "(slice_metric must not be specified)"
            )
        if [x, y, z].count(None) != 2:
            raise ValueError('Exactly one dimension must be specified')
        if x is not None:
            return await self._get_slice_x(x)
        if y is not None:
            return await self._get_slice_y(y)
        if z is not None:
            return await self._get_slice_z(z)

    @property
    def args(self):
        """Return the reconstruction argument proxy."""
        return self._proxy

    async def register_args(self, **kwargs):
        """Register reconstruction arguments as parameters."""
        params = {}
        for arg, doc in await self._proxy.get_parameters():
            if arg in ["slice_metric", "z_parameter"]:
                # Ask proxies for allowed values stored as slice_metrcics or z_parameters
                params[arg] = Selection(
                    await self._proxy.get_reco_arg(arg + "s"),
                    fget=self._make_getter(arg),
                    fset=self._make_setter(arg),
                    help=doc
                )
            elif arg in self.UNITS:
                unit = self.UNITS[arg]
                params[arg] = Quantity(
                    unit,
                    fget=self._make_getter(arg, unit=unit),
                    fset=self._make_setter(arg, unit=unit),
                    help=doc
                )
            else:
                params[arg] = Parameter(
                    fget=self._make_getter(arg),
                    fset=self._make_setter(arg),
                    help=doc
                )

        params["z_parameters"] = Parameter(fget=self._make_getter("z_parameters"))
        params["slice_metrics"] = Parameter(fget=self._make_getter("slice_metrics"))

        self.install_parameters(params)
        await self._set_args(**kwargs)

    def _make_getter(self, arg, unit=None):
        async def getter(instance):
            value = await self._proxy.get_reco_arg(arg)
            if value is not None and unit is not None:
                value *= unit

            return value

        return getter

    def _make_setter(self, arg, unit=None):
        async def setter(instance, value):
            if unit is not None:
                value = value.to(unit).magnitude
                if isinstance(value, np.ndarray):
                    value = value.tolist()

            await self._proxy.set_reco_arg(arg, value)

        return setter

    async def _set_args(self, **kwargs):
        for arg in kwargs:
            if arg not in self._params:
                raise AttributeError(
                    f"QuantifiedGeneralBackprojectArgs do not have attribute `{arg}'"
                )
            await self._params[arg].set(kwargs[arg])

    @abstractmethod
    async def update_darks(self, *args, **kwargs):
        """Update darks."""
        ...

    @abstractmethod
    async def update_flats(self, *args, **kwargs):
        """Update flats."""
        ...

    @abstractmethod
    async def get_volume_shape(self):
        """Return volume shape."""
        ...

    async def reconstruct(self, *args, **kwargs):
        """Reconstruct a volume from the available projections."""
        await self._reconstruct(*args, **kwargs)
        await self._show_slice()

    @background
    async def rereconstruct(self, slice_directory=None):
        """Rereconstruct cached projections and saved them to *slice_directory*, which is a full
        path.
        """
        await self._rereconstruct(slice_directory=slice_directory)
        await self._show_slice()

    async def _show_slice(self):
        if self.viewer and len(await self.get_volume_shape()) == 3:
            index = len(np.arange(*await self.get_region())) // 2
            await self.viewer.show(await self.get_slice(z=index))
            await self.viewer.set_title(await self.experiment.get_current_name())

    @abstractmethod
    @background
    async def find_parameter(self, parameter, region, metric='sag', z=None, store=False):
        """Find optimal parameter value in the *region* as [from, to, step] based on *metric* at
        height *z* and return it. If *store* is True, save the found value."""
        ...

    @background
    async def find_axis(self, region, z=None, store=False):
        """Find tomographic rotation axis."""
        return await self.find_parameter("center-position-x", region, z=z, store=store)

    @abstractmethod
    async def get_volume(self):
        """Return volume."""
        ...

    @abstractmethod
    async def _get_slice_x(self, index):
        ...

    @abstractmethod
    async def _get_slice_y(self, index):
        ...

    @abstractmethod
    async def _get_slice_z(self, index):
        ...

    async def _get_slice_directory(self):
        return self._slice_directory

    async def _set_slice_directory(self, slice_directory):
        self._slice_directory = str(slice_directory)


class PhaseGratingSteppingFourierProcessing(Addon):
    """
    Addon for a grating interferometry stepping experiment to process the raw data. The order of the
    acquisitions can be changed.
    """

    async def __ainit__(self, *, experiment, output_directory="contrasts", **kwargs):
        self._output_directory = output_directory
        self._dark_image = None
        self._reference_stepping = []
        self._object_stepping = []
        self.object_intensity = None
        self.object_phase = None
        self.object_visibility = None
        self.reference_intensity = None
        self.reference_phase = None
        self.reference_visibility = None
        self.intensity = None
        self.diff_phase = None
        self.visibility_contrast = None
        self.diff_phase_in_rad = None
        await super().__ainit__(experiment=experiment, **kwargs)

    def _make_consumers(self, acquisitions):
        consumers = {}
        addon = self if self.process_stepping.remote else None
        consumers[get_acq_by_name(acquisitions, 'darks')] = AcquisitionConsumer(
            self.process_darks,
            addon=addon
        )
        consumers[get_acq_by_name(acquisitions, 'reference_stepping')] = AcquisitionConsumer(
            self.process_stepping,
            addon=addon
        )
        consumers[get_acq_by_name(acquisitions, 'object_stepping')] = AcquisitionConsumer(
            self.process_stepping,
            addon=addon
        )

        return consumers

    async def get_object_intensity(self):
        """Return object intensity."""
        raise NotImplementedError

    async def get_object_phase(self):
        """Return object phase."""
        raise NotImplementedError

    async def get_object_visibility(self):
        """Return object visibility."""
        raise NotImplementedError

    async def get_reference_intensity(self):
        """Return reference intensity."""
        raise NotImplementedError

    async def get_reference_phase(self):
        """Return reference phase."""
        raise NotImplementedError

    async def get_reference_visibility(self):
        """Return reference visibility."""
        raise NotImplementedError

    async def get_intensity(self):
        """Return intensity."""
        raise NotImplementedError

    async def get_diff_phase(self):
        """Return the differential phase signal."""
        raise NotImplementedError

    async def get_visibility_contrast(self):
        """Return visibility contrast."""
        raise NotImplementedError

    async def get_diff_phase_in_rad(self):
        """Return the differential phase in radians."""
        raise NotImplementedError


def get_acq_by_name(acquisitions, name):
    """Get acquisition by *name* from a list of *acquisitions*."""
    for acq in acquisitions:
        if acq.name == name:
            return acq

    raise AddonError(f"Acquisition `{name}' not found")


class AddonError(Exception):
    """Addon errors."""


class OnlineReconstructionError(Exception):
    """Raised when online reconstruction fails."""
    pass
