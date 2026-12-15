import logging
import sys
from . import config

logging.basicConfig(stream=sys.stdout,
                    format=config.LOG_FORMAT)

from .result import Result
from .evaluation import Evaluation, Scans, Sequence
from . import io
from . import helpers

__all__ = ['Evaluation', 'Scans', 'Sequence', 'Result', 'io', 'helpers']

__version__ = '1.6.0'
