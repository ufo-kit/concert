import multiprocessing as mp
import subprocess
import sys

import numpy as np
from concert.ext.viewers import _start_command
from concert.tests import suppressed_logging


_MP_CTX = mp.get_context('spawn')


def test_viewers_import_without_pyqtgraph():
    """Non-GUI viewer utilities must not require the optional Qt backend."""
    script = """
import sys

class BlockPyQtGraph:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'pyqtgraph' or fullname.startswith('pyqtgraph.'):
            raise ImportError('pyqtgraph blocked for test')
        return None

sys.meta_path.insert(0, BlockPyQtGraph())
from concert.ext.viewers import _start_command
"""
    subprocess.run([sys.executable, '-c', script], check=True)


@suppressed_logging
def test_start_command():
    image = np.arange(25).reshape(5, 5).astype(np.float32)
    proc = _MP_CTX.Process(target=_start_command, args=("echo", image), daemon=False)
    proc.start()
    proc.join()
