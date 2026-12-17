"""
NeXus file format related utilities.

This module provides an HDF5-backed implementation of :class:`.Walker`.
"""
import logging
import posixpath

from concert.loghandler import AsyncLoggingHandlerCloser
from concert.storage import StorageError, Walker

try:
    import h5py
except ImportError:
    h5py = None


class Hdf5LoggingHandler(logging.StreamHandler):
    """Logging handler which writes records to an HDF5 dataset."""

    async def aflush(self) -> None:
        """Flush pending log records to the HDF5 file."""
        self.flush()

    async def aclose(self) -> None:
        """Flush and close the handler."""
        self.flush()
        self.close()


class Hdf5Walker(Walker):
    """Walk through groups and write image sequences in an HDF5 file."""

    async def __ainit__(
        self, *, root=None, dsetname='frames', hdf5=None, log=None, log_name='log', **kwargs
    ) -> None:
        """
        Initialize the walker at the root of writable HDF5 file or group *hdf5*.

        If *log* is a logger, attach an HDF5 logging handler which writes to
        *log_name*. The handler is also available as :attr:`log_handler`.
        """
        if hdf5 is None:
            hdf5 = root
        if h5py is None:
            raise ImportError("Hdf5Walker requires h5py")
        if not isinstance(hdf5, (h5py.File, h5py.Group)):
            raise TypeError("hdf5 must be a writable h5py File or Group")

        self._root_group = hdf5
        self.log_handler = None
        await super().__ainit__(root=hdf5.name, dsetname=dsetname, **kwargs)

        if log is not None:
            self.log_handler = await self.register_logger(
                logger_name=getattr(log, 'name', ''),
                log_level=getattr(log, 'level', logging.NOTSET),
                file_name=log_name,
            )
            if isinstance(log, logging.Logger):
                log.addHandler(self.log_handler)

    async def home(self) -> None:
        """Return to the root HDF5 group."""
        self._current = self._root_group

    async def _get_current(self) -> str:
        """Return the path of the current HDF5 group."""
        return self._current.name

    async def _descend(self, name: str) -> None:
        """Descend into *name*, creating missing groups."""
        if name in self._current:
            target = self._current[name]
            if not isinstance(target, h5py.Group):
                raise StorageError(f"`{target.name}' is not a group")
            self._current = target
            return
        self._current = self._current.create_group(name)

    async def _ascend(self) -> None:
        """Ascend to the parent group without leaving the walker root."""
        if self._current == self._root_group:
            raise StorageError(f"Cannot break out of `{self._root_group.name}'.")
        self._current = self._current.parent

    async def exists(self, *paths: str) -> bool:
        """Return whether *paths* exists below the current group."""
        if not paths:
            return True
        return posixpath.join(*paths) in self._current

    async def _create_writer(self, producer, dsetname=None):
        """Write all images from *producer* into one extensible dataset."""
        dsetname = dsetname or await self.get_dsetname()
        if dsetname in self._current:
            path = posixpath.join(self._current.name, dsetname)
            raise StorageError(f"`{path}' is not empty")

        dataset = None
        index = 0
        async for data in producer:
            if dataset is None:
                shape = (0,) + data.shape
                dataset = self._current.create_dataset(
                    dsetname,
                    shape=shape,
                    maxshape=(None,) + data.shape,
                    dtype=data.dtype,
                )
            elif data.shape != dataset.shape[1:]:
                raise StorageError(
                    f"Image shape {data.shape} does not match dataset shape "
                    f"{dataset.shape[1:]}"
                )

            dataset.resize(index + 1, axis=0)
            dataset[index] = data
            index += 1

        if dataset is not None:
            dataset.file.flush()

    async def register_logger(
        self, logger_name: str, log_level: int, file_name: str
    ) -> AsyncLoggingHandlerCloser:
        """Create an HDF5-backed logging handler in the current group."""
        del logger_name
        if file_name in self._current:
            dataset = self._current[file_name]
            if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 1:
                raise StorageError(f"`{dataset.name}' is not a one-dimensional dataset")
            if dataset.maxshape is None or dataset.maxshape[0] is not None:
                raise StorageError(f"`{dataset.name}' is not extensible")
        else:
            dataset = self._current.create_dataset(
                file_name,
                shape=(0,),
                maxshape=(None,),
                dtype=h5py.string_dtype(encoding='utf-8'),
            )

        handler = Hdf5LoggingHandler(Hdf5Stream(dataset))
        handler.setLevel(log_level)
        return handler

    async def log_to_json(self, payload: str, filename: str = "experiment.json") -> None:
        """Write JSON *payload* to a scalar string dataset named *filename*."""
        if filename in self._current:
            del self._current[filename]
        self._current.create_dataset(
            filename,
            data=payload,
            dtype=h5py.string_dtype(encoding='utf-8'),
        )
        self._current.file.flush()


class Hdf5Stream:
    """Append text written by a logging handler to an HDF5 dataset."""

    def __init__(self, dataset):
        self._dset = dataset

    def write(self, data):
        """Append logging *data* to the dataset."""
        if not data:
            return 0
        index = self._dset.shape[0]
        self._dset.resize(index + 1, axis=0)
        self._dset[index] = data
        return len(data)

    def flush(self):
        """Flush the stream's HDF5 file."""
        self._dset.file.flush()
