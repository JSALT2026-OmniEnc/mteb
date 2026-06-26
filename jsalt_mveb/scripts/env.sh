# Source this before running mteb. Shared HF cache for MVEB on CLSP.
#
# Strategy: the staged datasets are wired into $HF_HOME/hub as a proper blob cache
# (see wire_hf_cache.py). Compute nodes here HAVE outbound internet, so we run ONLINE:
# datasets resolves tiny repo metadata over the network and serves the multi-GB parquet
# bytes from our local blobs (no 234GB re-download). HF auth token is symlinked at
# $HF_HOME/token.
export HF_HOME=/export/jsalt26/omnienc/hf
export TOKENIZERS_PARALLELISM=false

# Do NOT enable offline mode: repo-id metadata resolution needs the API, and the
# cache only avoids byte re-downloads. (Air-gapped nodes would instead require a
# prebuilt arrow cache.)
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
