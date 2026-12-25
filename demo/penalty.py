"""A separate penalty for each variable, given as a list in column order. Does it land on the same variable?"""
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from lifelines import CoxTimeVaryingFitter
from lifelines.datasets import load_dfcv

data = load_dfcv()
fit = CoxTimeVaryingFitter(penalizer=np.array([0, 0.01])).fit(data, id_col="id", start_col="start", stop_col="stop", event_col="event")
print("columns:", [c for c in data.columns if c in ("group", "z")], " coefficients:", fit.params_.round(3).to_dict())
