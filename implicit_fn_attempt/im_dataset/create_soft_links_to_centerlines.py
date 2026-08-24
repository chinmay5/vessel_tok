import re

def get_dataset_name(path) -> str:
    # /mnt/elephant/supro/dataset/all_graph_data/AeroPath/voreen/voreen_output
    match = re.search(r'(?<=/all_graph_data/)[^/]+', path)
    extra_string = ""
    if "artery" in path:
        extra_string = "_artery"
    if "vein" in path:
        extra_string = "_vein"
    if match:
        return f"{match.group(0)}{extra_string}"
    raise ValueError(f"Could not extract dataset name from path: {path}")


