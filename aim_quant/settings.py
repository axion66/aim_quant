import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

HISTORY = 100
HORIZONS = (1, 5, 10)
TICKERS = ("QCOM", "NFLX", "PFE", "CAT")
START = "2017-01-03"
END = "2020-06-10"
TRAIN_END = "2018-12-31"
VAL_END = "2019-06-28"
DATA_ID = "Zihan1004/FNSPID"
DATA_REV = "bf9189c41527198897d1af3e17b1a0095279fc45"
TIME_ID = "amazon/chronos-t5-tiny"
TIME_REV = "29d808298f1a62493e7b9a5e08529d0d930fa189"
TEXT_ID = "ProsusAI/finbert"
TEXT_REV = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
CAP = 3
TOKENS = 64
WIDTH = 768


def model_source(name):
    """A local copy of the pinned snapshot can be used for offline runs."""
    value = os.environ.get("AIM_" + name.upper() + "_DIR")
    if value:
        return str(Path(value).resolve()), {"local_files_only": True}
    model_id, revision = (TEXT_ID, TEXT_REV) if name == "finbert" else (TIME_ID, TIME_REV)
    return model_id, {"revision": revision}


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as fh:
        json.dump(obj, fh, indent=2, allow_nan=False)
        fh.write("\n")
    os.replace(fh.name, path)


def device_for(request):
    import torch
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if request == "auto" else request)
