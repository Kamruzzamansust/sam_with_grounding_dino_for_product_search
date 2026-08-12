import faiss
import pandas as pd

from . import config


def load_index() -> faiss.Index:
    return faiss.read_index(str(config.INDEX_PATH))


def load_catalog_metadata() -> pd.DataFrame:
    return pd.read_parquet(config.CATALOG_METADATA_PATH)
