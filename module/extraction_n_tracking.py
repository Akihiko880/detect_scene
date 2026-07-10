from .person_detection import detect_all
# from module.person_reid import extract_all_embeddings
from .person_cluster import cluster_all


def run_person_pipeline(json_file, orientation):
    detect_all(json_file, orientation)
    # extract_all_embeddings(json_file, orientation)
    cluster_all(orientation)