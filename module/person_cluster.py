from __future__ import annotations
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize


@dataclass
class PersonEmbedding:
    track_id: int
    frame_id: int
    embedding: np.ndarray


class PersonCluster:

    def __init__( self, eps: float = 0.45, min_samples: int = 2, metric: str = "cosine", ):
        self.cluster = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=metric,
        )

    def fit(self, embeddings: List[PersonEmbedding]) -> Dict:

        if not embeddings: return {}
        features = np.array( [e.embedding for e in embeddings], dtype=np.float32, )
        features = normalize(features)
        labels = self.cluster.fit_predict(features)
        results = {}
        for item, label in zip(embeddings, labels):
            results.setdefault(int(label), []).append( { "track_id": item.track_id, "frame_id": item.frame_id, } )
        return results
    
def cluster_all(orientation: str):
    print(f"Clustering persons for {orientation}")
    cluster = PersonCluster()
    embeddings = []
    results = cluster.fit(embeddings)
    output = Path("output") / orientation
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "person_clusters.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)