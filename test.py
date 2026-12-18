"""Evaluate trained CFM using BasicSR's paired test pipeline."""
from pathlib import Path

import archs
import data
import losses
import models
from basicsr.test import test_pipeline

if __name__ == '__main__':
    test_pipeline(str(Path(__file__).resolve().parent))
