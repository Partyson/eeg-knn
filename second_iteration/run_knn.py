"""Evaluate the first iteration's Welch band-power k-NN on DTU-AAD and KUL-AAD."""

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
TASKS = {
    "zenodo_dtu": (
        "auditory_attention_left_right_2class",
        {"male_left": 0, "female_left": 0, "male_right": 1, "female_right": 1},
    ),
    "zenodo_kul": (
        "auditory_attention_attended_side_2class",
        {"attended_left": 0, "attended_right": 1},
    ),
}
BANDS = ((4, 8), (8, 13), (13, 20), (20, 30))


def read_features(path: Path, classes: dict[str, int]):
    with h5py.File(path, "r") as cache:
        data = cache["data"]
        sfreq = float(cache.attrs["sfreq"])
        event_map = json.loads(cache.attrs["label_map"])
        event_codes = cache["epoch_meta/event_code"][:]
        sources = cache["epoch_meta/source_group"].asstr()[:]
        indices = np.flatnonzero(
            np.isin(event_codes, [int(code) for code, name in event_map.items() if name in classes])
        )
        if not len(indices):
            raise ValueError(f"No task labels in {path}. Found {event_map!r}")

        labels = np.array([classes[event_map[str(code)]] for code in event_codes[indices]])
        source_subject = {}
        for source in np.unique(sources[indices]):
            match = re.search(r"S\d+", source)
            if match is None:
                raise ValueError(f"Cannot identify subject from {source!r} in {path}")
            source_subject[source] = match.group()
        subjects = np.array([source_subject[source] for source in sources[indices]])
        features = np.empty((len(indices), data.shape[1] * len(BANDS)), dtype=np.float32)
        nperseg = min(round(sfreq), data.shape[2])

        for start in range(0, len(indices), 128):
            stop = start + 128
            batch = indices[start:stop]
            epochs = data[batch[0]:batch[-1] + 1][batch - batch[0]]
            frequencies, psd = welch(
                epochs, fs=sfreq, window="hamming", nperseg=nperseg,
                noverlap=nperseg // 2, axis=-1,
            )
            powers = [
                psd[..., (frequencies >= low) & (frequencies < high)].mean(axis=-1)
                for low, high in BANDS
            ]
            features[start:stop] = np.log10(np.maximum(np.concatenate(powers, axis=1), 1e-30))

    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite features in {path}")
    return features, labels, subjects


def evaluate(dataset: str, task: str, features, labels, subjects):
    if len(np.unique(subjects)) < 3:
        raise ValueError("Nested subject-level cross-validation requires at least three subjects")
    for subject in np.unique(subjects):
        if set(labels[subjects == subject]) != {0, 1}:
            raise ValueError(f"{dataset}/{subject} must have both target classes")

    model = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("knn", KNeighborsClassifier(algorithm="brute")),
    ])
    rows = []

    for train, test in LeaveOneGroupOut().split(features, labels, subjects):
        x_train, y_train, train_subjects = features[train], labels[train], subjects[train]
        x_test, y_test = features[test], labels[test]
        inner = list(GroupKFold(min(3, len(np.unique(train_subjects)))).split(
            x_train, y_train, train_subjects,
        ))
        min_train_size = min(len(split_train) for split_train, _ in inner)
        search = GridSearchCV(
            model,
            {
                "select__k": [k for k in (16, 32) if k < features.shape[1]] + ["all"],
                "knn__n_neighbors": [k for k in (3, 7, 15) if k <= min_train_size] or [1],
            },
            cv=inner,
            scoring="balanced_accuracy",
            error_score="raise",
        )
        search.fit(x_train, y_train)
        dummy = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
        subject = subjects[test[0]]
        for name, prediction in [("knn", search.predict(x_test)), ("dummy", dummy.predict(x_test))]:
            rows.append({
                "dataset": dataset,
                "task": task,
                "subject": subject,
                "model": name,
                "n_train_epochs": len(train),
                "n_test_epochs": len(test),
                "n_left": int(np.count_nonzero(y_test == 0)),
                "n_right": int(np.count_nonzero(y_test == 1)),
                "accuracy": accuracy_score(y_test, prediction),
                "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
                "macro_f1": f1_score(y_test, prediction, average="macro", zero_division=0),
                "selected_features": search.best_params_["select__k"] if name == "knn" else "",
                "neighbors": search.best_params_["knn__n_neighbors"] if name == "knn" else "",
            })
        print(f"{dataset} {subject}: k-NN balanced accuracy = {rows[-2]['balanced_accuracy']:.4f}",
              flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--dataset", choices=TASKS, nargs="+", default=list(TASKS))
    args = parser.parse_args()
    paths = {dataset: args.data_dir / f"{dataset}.hdf5" for dataset in args.dataset}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        parser.error(f"Missing EEG-Arena caches: {', '.join(missing)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    with threadpool_limits(limits=4):
        for dataset, path in paths.items():
            task, classes = TASKS[dataset]
            print(f"Reading {path}", flush=True)
            results = evaluate(dataset, task, *read_features(path, classes))
            results.to_csv(args.output_dir / f"{dataset}_loso.csv", index=False)
            all_results.append(results)
    detailed = pd.concat(all_results)
    summary = detailed.groupby(["dataset", "task", "model"], as_index=False).agg(
        n_subjects=("subject", "size"),
        n_epochs=("n_test_epochs", "sum"),
        accuracy_mean=("accuracy", "mean"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
    )
    filename = "summary.csv" if len(paths) == len(TASKS) else f"{next(iter(paths))}_summary.csv"
    summary.to_csv(args.output_dir / filename, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
