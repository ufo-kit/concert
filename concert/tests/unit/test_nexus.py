import logging
import tempfile

import numpy as np
import pytest

h5py = pytest.importorskip('h5py')

from concert.coroutines.base import async_generate
from concert.ext.nexus import Hdf5Walker
from concert.storage import StorageError
from concert.tests import TestCase


class TestHdf5Walker(TestCase):
    """Test the HDF5 implementation of the walker contract."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.file = tempfile.NamedTemporaryFile(suffix='.h5')
        self.hdf5 = h5py.File(self.file.name, 'w')
        self.walker = await Hdf5Walker(hdf5=self.hdf5)
        self.image = np.ones((2, 3), dtype=np.float32)

    def tearDown(self):
        self.hdf5.close()
        self.file.close()

    async def test_traversal(self):
        self.assertEqual(await self.walker.get_root(), '/')
        self.assertEqual(await self.walker.get_current(), '/')

        await self.walker.descend('foo')
        await self.walker.descend('bar')
        self.assertEqual(await self.walker.get_current(), '/foo/bar')
        self.assertTrue(await self.walker.exists())
        self.assertIn('/foo/bar', self.hdf5)

        await self.walker.home()
        with self.assertRaises(StorageError):
            await self.walker.ascend()

    async def test_group_as_root(self):
        group = self.hdf5.create_group('root')
        walker = await Hdf5Walker(hdf5=group)
        self.assertEqual(await walker.get_root(), '/root')
        self.assertEqual(await walker.get_current(), '/root')
        with self.assertRaises(StorageError):
            await walker.ascend()

    async def test_write_and_named_writer(self):
        await self.walker.write(async_generate([self.image, self.image]))
        np.testing.assert_array_equal(self.hdf5['frames'][:], [self.image, self.image])

        await self.walker.create_writer(
            async_generate([self.image]), name='inside', dsetname='custom'
        )
        self.assertEqual(await self.walker.get_current(), '/')
        np.testing.assert_array_equal(self.hdf5['inside/custom'][0], self.image)

        with self.assertRaises(StorageError):
            await self.walker.write(async_generate([self.image]), dsetname='frames')

    async def test_reject_shape_change(self):
        images = [self.image, np.ones((3, 2), dtype=np.float32)]
        with self.assertRaises(StorageError):
            await self.walker.write(async_generate(images))

    async def test_logging_and_metadata(self):
        handler = await self.walker.register_logger('test', logging.INFO, 'run.log')
        logger = logging.getLogger(f'{__name__}.{id(self)}')
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
        logging.disable(logging.NOTSET)
        logger.info('message')
        await handler.aflush()
        logger.removeHandler(handler)
        await handler.aclose()

        self.assertEqual(self.hdf5['run.log'].asstr()[0], 'message\n')

        await self.walker.log_to_json('{"value": 1}')
        self.assertEqual(self.hdf5['experiment.json'].asstr()[()], '{"value": 1}')
