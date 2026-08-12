import faiss
import numpy as np
import pandas as pd


def recommend(query_image, encoder, index, catalog_df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    embedding = encoder.encode_image(query_image).astype("float32").reshape(1, -1)
    faiss.normalize_L2(embedding)
    scores, indices = index.search(embedding, top_k)

    rows = catalog_df.iloc[indices[0]][["posting_id", "image", "title", "label_group"]].copy()
    rows.insert(0, "rank", np.arange(1, len(rows) + 1))
    rows["similarity"] = np.round(scores[0], 4)
    return rows.reset_index(drop=True)
