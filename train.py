"""Train CFM with BasicSR's normal project pipeline."""
from pathlib import Path

import archs
import data
import losses
import models
import basicsr.train as basicsr_train

from cfm.basicsr_compat import load_resume_state

if __name__ == '__main__':
    basicsr_train.load_resume_state = load_resume_state
    basicsr_train.train_pipeline(str(Path(__file__).resolve().parent))
