import pandas as pd
import pytest

from titanic.config import TRAIN_CSV


@pytest.fixture(scope="session")
def train_df() -> pd.DataFrame:
    return pd.read_csv(TRAIN_CSV)
