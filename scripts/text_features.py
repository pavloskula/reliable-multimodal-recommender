"""Fit plot genre baselines and export TF-IDF/SVD features by movie ID."""

import sys

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from threadpoolctl import threadpool_limits

from content_data import (
    THRESHOLDS, branch_arguments, export_features, label_matrix, load_partitions,
    validation_metrics, write_json,
)


def run(args):
    partitions, audit = load_partitions(args)
    usable = {partition: [row for row in rows if row["overview"]] for partition, rows in partitions.items()}
    train, validation, catalog = (usable[name] for name in ("train", "validation", "catalog"))
    if not train or not validation:
        raise ValueError("Training and validation both need nonempty plots")
    genres = audit["genres"]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1 if args.smoke else 2,
                           max_features=20_000, sublinear_tf=True, dtype=np.float32)
    train_terms = tfidf.fit_transform([row["overview"] for row in train])
    if not 1 <= args.dimensions <= min(train_terms.shape):
        raise ValueError(f"Requested SVD width {args.dimensions} for training matrix {train_terms.shape}")
    projection = TruncatedSVD(n_components=args.dimensions, random_state=audit["seed"])
    classifier = OneVsRestClassifier(LogisticRegression(max_iter=300, random_state=audit["seed"]))
    with threadpool_limits(limits=2):
        projection.fit(train_terms)
        classifier.fit(train_terms, label_matrix(train, genres))
        probabilities = classifier.predict_proba(tfidf.transform([row["overview"] for row in validation]))
        vectors = (projection.transform(tfidf.transform([row["overview"] for row in catalog]))
                   if catalog else np.empty((0, args.dimensions), dtype=np.float32))
    metrics = validation_metrics(train, validation, genres, probabilities)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exported = export_features(args.output_dir / "features.npz", partitions["catalog"], catalog, vectors, args.dimensions)
    coverage = {name: {"movies": len(rows), "with_plot": len(usable[name]),
                       "missing_plot": len(rows) - len(usable[name])} for name, rows in partitions.items()}
    config = {
        "branch": "text", "smoke": args.smoke, "seed": audit["seed"], "input_sha256": audit["sha256"],
        "genres": genres, "threshold_grid": THRESHOLDS,
        "threshold_selection": "Highest validation macro F1, then closest to 0.5, then lower threshold.",
        "tfidf": {"ngram_range": [1, 2], "min_df": tfidf.min_df, "max_features": tfidf.max_features,
                  "sublinear_tf": tfidf.sublinear_tf, "learned_terms": len(tfidf.vocabulary_)},
        "classifier": {"estimator": "OneVsRestClassifier(LogisticRegression)", "max_iter": 300,
                       "solver": "lbfgs", "C": 1.0},
        "projection": {"estimator": "TruncatedSVD", "dimensions": args.dimensions}, "blas_threads": 2,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                     "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
    }
    joblib.dump({"tfidf": tfidf, "projection": projection, "classifier": classifier, "genres": genres,
                 "threshold": metrics["threshold"]}, args.output_dir / "text_model.joblib")
    write_json(args.output_dir / "config.json", config)
    write_json(args.output_dir / "validation_metrics.json", {"smoke": args.smoke, "coverage": coverage,
                                                              "features": exported, "validation": metrics})
    print(f"Wrote text features and validation metrics to {args.output_dir}")


def main():
    parser = branch_arguments(__doc__)
    parser.add_argument("--dimensions", type=int, default=128)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
