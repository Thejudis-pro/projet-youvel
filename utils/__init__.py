# utils package init
# Expose data loader functions by default. Visualization imports are left
# out to avoid requiring matplotlib at package import time.
from .data_loader import make_regression_data, make_classification_data, load_blob_dataset_5classes

__all__ = ["make_regression_data", "make_classification_data", "load_blob_dataset_5classes"]
