import logging
import sys
from . import config

logging.basicConfig(stream=sys.stdout,
                    format=config.LOG_FORMAT)

from .result import FitResult, Result
from .evaluation import Evaluation, Scans, Sequence
from . import io
from . import helpers

__all__ = ['Evaluation', 'Scans', 'Sequence', 'Result', 'FitResult', 'io', 'helpers']

__version__ = '2.0.0'
