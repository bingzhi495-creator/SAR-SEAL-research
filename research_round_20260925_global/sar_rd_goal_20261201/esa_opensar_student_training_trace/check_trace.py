"""Read scalar training metadata from the pinned public OpenSAR student.

The archive is fetched into memory. Pickle opcodes are scanned as data; no
checkpoint objects are loaded.
"""
import hashlib
import io
import json
import math
import pickletools
import urllib.request
import zipfile

REPO = "https://huggingface.co/opensar-insight/vessel-detection-model"
REVISION = "d585f64625f03d7240f554a78eaec1f462139e65"
MODEL = "yolo26n-pose_feature_kd_from_s_640_300ep_feat4_lightweight.pt"
SHA256 = "74318f5e531e7e76b92ad682f8465a76c8270ce9e5c3f73a043159e826c7c671"
SIZE = 5_860_718
ARGUMENTS = (
    "model", "epochs", "patience", "batch", "nbs", "imgsz", "pretrained",
    "optimizer", "cos_lr", "resume", "amp", "lr0", "lrf", "warmup_epochs",
)
VALIDATION = tuple(
    f"metrics/{metric}({kind})"
    for kind in ("B", "P")
    for metric in ("precision", "recall", "mAP50", "mAP50-95")
)
PUT = {"BINPUT", "LONG_BINPUT"}
GET = {"BINGET", "LONG_BINGET"}
NUMERIC = {"BININT", "BININT1", "BININT2", "BINFLOAT"}


def section(operations, name):
    start, = (
        i for i, op in enumerate(operations) if op == ("BINUNICODE", name)
    )
    return start


def scalars(operations, resolve, names):
    values = {}
    for i, (opcode, name) in enumerate(operations):
        if opcode != "BINUNICODE" or name not in names:
            continue
        offset = i + 1 + (operations[i + 1][0] in PUT)
        kind, value = resolve(operations[offset])
        if kind in NUMERIC | {"BINUNICODE", "NONE"}:
            values[name] = value
        elif kind in {"NEWTRUE", "NEWFALSE"}:
            values[name] = kind == "NEWTRUE"
    if set(values) != set(names):
        raise ValueError("Checkpoint does not contain the expected scalar fields")
    return values


def curves(ops):
    if [kind for kind, _ in ops[:4]] != [
        "LONG_BINPUT", "EMPTY_DICT", "LONG_BINPUT", "MARK",
    ]:
        raise ValueError("Unexpected training log header")
    result = {}
    index = 4
    while ops[index][0] != "SETITEMS":
        kind, key = ops[index]
        if kind != "BINUNICODE" or [op for op, _ in ops[index + 1:index + 5]] != [
            "LONG_BINPUT", "EMPTY_LIST", "LONG_BINPUT", "MARK",
        ]:
            raise ValueError("Unexpected training log column")
        index += 5
        values = []
        while ops[index][0] != "APPENDS":
            kind, value = ops[index]
            if kind not in NUMERIC or not math.isfinite(value):
                raise ValueError("Expected a finite numeric log entry")
            values.append(value)
            index += 1
        result[key] = values
        index += 1
    return result


def summarize(payload):
    if len(payload) != SIZE or hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected public checkpoint content")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        marker, = (name for name in archive.namelist() if name.endswith("/data.pkl"))
        if archive.getinfo(marker).file_size >= 1_000_000:
            raise ValueError("Oversize checkpoint metadata")
        operations = [
            (op.name, arg) for op, arg, _ in pickletools.genops(archive.read(marker))
        ]
    memo = {
        arg: operations[i - 1]
        for i, (kind, arg) in enumerate(operations) if kind in PUT
    }

    def resolve(op):
        return memo[op[1]] if op[0] in GET else op

    args_start = section(operations, "train_args")
    metrics_start = section(operations, "train_metrics")
    log_start = section(operations, "train_results")
    args = scalars(operations[args_start + 1:metrics_start], resolve, ARGUMENTS)
    metrics = scalars(operations[metrics_start + 1:log_start], resolve, (*VALIDATION, "fitness"))
    stored_epoch = scalars(operations[:100], resolve, ("epoch",))["epoch"]
    log = curves(operations[log_start + 1:])
    epoch = log["epoch"]
    if epoch != list(range(1, len(epoch) + 1)) or any(
        len(values) != len(epoch) for values in log.values()
    ):
        raise ValueError("Expected a contiguous training log")
    matches = [
        number for i, number in enumerate(epoch)
        if all(format(log[name][i], ".6g") == format(metrics[name], ".6g") for name in VALIDATION)
    ]
    chosen, = matches
    scores = [
        box + pose for box, pose in zip(log["metrics/mAP50-95(B)"], log["metrics/mAP50-95(P)"])
    ]
    if scores.index(max(scores)) + 1 != chosen:
        raise ValueError("Checkpoint metrics do not match the validation peak")
    return {
        "public_checkpoint": f"{REPO}/blob/{REVISION}/{MODEL}",
        "sha256": SHA256,
        "bytes": SIZE,
        "training_arguments": args,
        "logged_epochs": len(epoch),
        "training_seconds_at_final_logged_epoch": log["time"][-1],
        "saved_epoch_field": stored_epoch,
        "checkpoint_epoch_inferred_from_validation_columns": chosen,
        "validation_columns_matched": len(VALIDATION),
        "epochs_since_checkpoint": epoch[-1] - chosen,
        "optimizer_updates_verified": False,
    }


def main():
    source = f"{REPO}/resolve/{REVISION}/{MODEL}"
    with urllib.request.urlopen(source, timeout=35) as response:
        payload = response.read(SIZE + 1)
    print(json.dumps(summarize(payload), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
