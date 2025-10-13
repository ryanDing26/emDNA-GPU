import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import LBFGS
from scipy.optimize import minimize
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple, List, Optional
import time
import re
import warnings