"""Leakage-free preparation of the KronoDroid real-device data.

Usage: python3 prep.py <csv dir> <out.parquet> [prefix: real (default) | emu]
"""
import sys
import numpy as np
import pandas as pd

# Columns removed from the model input, with the reason (reported in the paper).
LEAK = {
    "Detection_Ratio": "VirusTotal AV detection ratio: derived from the label source",
    "Scanners": "VirusTotal scanner count",
    "TimesSubmitted": "VirusTotal submission count",
    "MalFamily": "malware family name: label information",
    "Package": "identifier",
    "sha256": "identifier",
    "NrContactedIps": "constant (always 0)",
}
# emulator subset only: FilesInsideAPK is 0 for every malware sample and never for benign ones
# (a collection artifact that separates the classes perfectly)
LEAK_EMU = {"FilesInsideAPK": "collection artifact in the emulator files: 0 for all malware"}
DATE_COLS = ["EarliestModDate", "HighestModDate"]  # kept for splitting only


def load(src, prefix="real"):
    b = pd.read_csv(f"{src}/{prefix}_legitimate_v1.csv", low_memory=False)
    m = pd.read_csv(f"{src}/{prefix}_malware_v1.csv", low_memory=False)
    d = pd.concat([b, m], ignore_index=True)
    # the emulator files name the two timestamps differently
    return d.rename(columns={"FirstModDate": "EarliestModDate", "LastModDate": "HighestModDate"})


def feature_groups(cols):
    cols = list(cols)
    end = cols.index("syscall_983042")
    start = cols.index("execve")
    dynamic = cols[start:end + 1]
    summary = ["nr_syscalls", "nr_permissions", "normal", "dangerous",
               "signature", "custom_yes", "nr_custom", "total_perm"]
    metadata = ["CFileSize", "UFileSize", "FilesInsideAPK", "Activities",
                "NrIntServices", "NrIntServicesActions", "NrIntActivities",
                "NrIntActivitiesActions", "NrIntReceivers", "NrIntReceiversActions",
                "TotalIntentFilters", "NrServices"]
    skip = set(dynamic) | set(summary) | set(metadata) | set(LEAK) | set(DATE_COLS) | {"Malware", "date", "family"}
    static = [c for c in cols if c not in skip]
    return {"static": static, "dynamic": dynamic, "summary": summary, "metadata": metadata}


def main(src, out, prefix="real"):
    d = load(src, prefix)
    n0 = len(d)
    t = pd.to_datetime(d["HighestModDate"], errors="coerce", format="%m/%d/%Y")
    valid = t.dt.year.between(2008, 2020)
    groups = feature_groups(d.columns)
    d = d[valid].copy()
    d["date"] = t[valid]
    n_date = len(d)
    feats = sum(groups.values(), [])
    d[feats] = d[feats].apply(pd.to_numeric, errors="coerce").fillna(0)
    # exact duplicates on model input; drop conflicting-label duplicates entirely
    key = pd.util.hash_pandas_object(d[feats], index=False)
    d = d.assign(_k=key.values)
    conflict = d.groupby("_k")["Malware"].transform("nunique") > 1
    d = d[~conflict].drop_duplicates("_k").drop(columns="_k")
    # malware family is kept ONLY as a training signal (contrastive loss), never as model input
    d["family"] = np.where(d["Malware"] == 1, d["MalFamily"].fillna("unknown").astype(str), "benign")
    if prefix == "emu":
        feats = [c for c in feats if c not in LEAK_EMU]
    out_cols = ["Malware", "date", "family"] + feats
    d[out_cols].sort_values("date").reset_index(drop=True).to_parquet(out)
    print(f"rows: raw={n0} valid_date={n_date} final={len(d)} "
          f"(benign={int((d.Malware==0).sum())}, malware={int((d.Malware==1).sum())})")
    print({k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
