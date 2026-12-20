"""Локальная модель извлечения и ранжирования кандидатов цены покупателя."""

import argparse
import csv
import json
import os
import re
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

SCALE_RE = r"(?:тыс(?:яч(?:и|у|а)?|ч)?|тыщ[аиу]?|миллион(?:а|ов)?|мил+|млн|мл|лям(?:а|ов)?|[тткkм])"
CUR_RE = r"(?:[₽$€]|(?:руб(?:лей|ля|ль)?|р|рэ)\b)"
WORD_RE = (
    r"(?:миллион\w*|милион|лям\w*|тыся[чщ]\w*|тыщ\w*|сотк\w*|сто|полтора|"
    r"две(?:сти)?|триста|четыреста|(?:пять|шесть|семь|восемь|девять)сот|"
    r"двадцать|тридцать|сорок|[а-яё]+(?:надцать|десят)|пять|три|два|шесть|"
    r"семь|восемь|девять|десять|четыре|полтинник|косарь|один)"
)
CANDIDATE_RE = re.compile(
    rf"(?:\d+(?:[.,]\d+|[ \xa0]\d{{3}}\b|[ \xa0]\d{{3}}(?=[ркт]))*|\b{WORD_RE}\b(?: +{WORD_RE}\b)*)"
    rf"(?:[ \xa0]*{SCALE_RE}(?=\b|\.?р))?(?:[ \xa0]*\.?[ \xa0]*{CUR_RE})?",
    re.IGNORECASE,
)

CONTEXT_PATTERNS = (
    r"за\s*$",
    r"до\s*$",
    r"по\s*$",
    r"на\s*$",
    r"бюдж|рассчит|предел|район|улож|расчет|планир|искал|ищу",
    r"макси|край|потолок|больше|дороже|готов|предлаг|предлож|соглас|устро|дам|отда[юм]|заб[ие]р|купл|могу|возьм|можно",
    r"скид|скин|уступ|доплат|обмен|сбро|торг",
    r"стои|цена|сколько|выйдет|сайт|выходит|в объяв",
    r"год|время|размер|кв|этаж|комн|кг|дн|час|метр|сут|руб за|минут",
    r"[-–—]\s*$",
)


def resolve_data_dir(explicit_dir=None):
    """Находит директорию с исходными CSV без привязки к абсолютным путям."""
    here = Path(__file__).resolve().parent
    candidates = (
        [Path(explicit_dir)]
        if explicit_dir
        else [Path.cwd(), here, here.parent]
    )
    for folder in candidates:
        if all((folder / f"{s}.csv").is_file() for s in ("train", "val", "test")):
            return folder.resolve()
    raise FileNotFoundError(
        "Не найдены train.csv, val.csv и test.csv. Укажите путь через --data-dir."
    )


def read_split(data_dir, split):
    with (Path(data_dir) / f"{split}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_messages(row):
    return json.loads(row["payload"])


def buyer_texts(row):
    return [m["text"] for m in parse_messages(row) if m["side"] is False]


def normalize_context(text):
    lowered = text.lower().replace("ё", "е")
    masked_digits = re.sub(r"\d+(?:[.,]\d+)*", "0", lowered)
    return re.sub(r"\s+", " ", masked_digits).strip()


def extract_examples(data_dir, split):
    """Извлекает кандидатов из реплик покупателя (side=false) и строит признаки."""
    for row_idx, row in enumerate(read_split(data_dir, split)):
        mm = parse_messages(row)
        masked = [
            re.sub(
                r"<[A-Z_0-9#-]+>|\\u[0-9a-fA-F]{4}",
                lambda m: " " * len(m[0]),
                m["text"],
            )
            for m in mm
        ]
        candidates = [
            (msg_idx, match)
            for msg_idx, text in enumerate(masked)
            if not mm[msg_idx]["side"]
            for match in CANDIDATE_RE.finditer(text)
        ]
        for cand_idx, (msg_idx, match) in enumerate(candidates):
            text = masked[msg_idx]
            span_text = match[0]
            before = text[: match.start()].strip()
            after = text[match.end() :].strip()
            left = normalize_context(before)[-55:]
            right = normalize_context(after)[:55]
            prev_msg = normalize_context(masked[msg_idx - 1])[-90:] if msg_idx else ""
            next_msg = (
                normalize_context(masked[msg_idx + 1])[:100]
                if msg_idx + 1 < len(masked)
                else ""
            )
            tail = normalize_context(" ".join(masked[msg_idx + 1 : msg_idx + 4]))[:160]
            full_ctx = left + " @ " + right
            digits = re.sub(r"\D", "", span_text)

            features = [int(row["vertical"] == v) for v in VERTICALS] + [
                len(candidates),
                cand_idx,
                len(candidates) - cand_idx,
                len(mm),
                msg_idx,
                len(mm) - msg_idx,
                len(before),
                len(after),
                len(text),
                len(span_text),
                len(digits),
                len(digits) - len(digits.rstrip("0")),
                int(digits[:8] or 0),
                int(digits[:1] or 0),
                bool(re.search("[а-я₽k$]", span_text, re.IGNORECASE)),
                "." in span_text,
                "," in span_text,
                " " in span_text,
                "?" in text,
                text.count("?"),
                len(re.findall(r"\d+", text)),
                span_text in " ".join(masked[:msg_idx]),
                span_text in " ".join(masked[msg_idx + 1 :]),
                msg_idx > 0 and mm[msg_idx - 1]["side"],
                msg_idx + 1 < len(masked) and mm[msg_idx + 1]["side"],
            ]
            for pattern in CONTEXT_PATTERNS:
                features.extend(
                    bool(re.search(pattern, view))
                    for view in (left, right, prev_msg, next_msg)
                )

            text_views = [
                full_ctx,
                "# " + left[-22:] + " @ " + right[:22] + " #",
                prev_msg + " | " + next_msg,
                tail,
            ]
            label = int(row.get("target") == span_text)
            yield split, row_idx, span_text, label, features, text_views


def train_and_predict(data_dir, verbose=True):
    """Обучает TF-IDF + LogisticRegression + CatBoost на train.csv и оценивает val/test."""
    data = [
        item
        for split in ("train", "val", "test")
        for item in extract_examples(data_dir, split)
    ]
    splits, ids, _spans, labels, feat_rows, texts = zip(*data)
    n_train = splits.count("train")
    y = np.array(labels)
    features = np.array(feat_rows, dtype=float)

    if verbose:
        print(
            f"Кандидаты: train={n_train}, всего={len(data)}, положительных в train={int(y[:n_train].sum())}",
            flush=True,
        )

    for col in zip(*texts):
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=4,
            sublinear_tf=True,
            dtype=np.float32,
        )
        x_train = vectorizer.fit_transform(col[:n_train])
        x_eval = vectorizer.transform(col[n_train:])
        oof_scores = np.zeros(len(y))
        for tr_idx, va_idx in GroupKFold(4).split(x_train, groups=ids[:n_train]):
            clf = LogisticRegression(C=8, solver="liblinear", max_iter=120)
            clf.fit(x_train[tr_idx], y[tr_idx])
            oof_scores[va_idx] = clf.decision_function(x_train[va_idx])
            oof_scores[n_train:] += clf.decision_function(x_eval) / 4
        features = np.column_stack([features, oof_scores])

    ensemble_preds = []
    for seed in range(4):
        cb = CatBoostClassifier(
            iterations=390,
            depth=6,
            learning_rate=0.075,
            l2_leaf_reg=2,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=6,
        )
        cb.fit(features[:n_train], y[:n_train])
        ensemble_preds.append(cb.predict_proba(features[n_train:])[:, 1])

    out = {"val": {}, "test": {}}
    for (split, row_idx, span_text, *_), prob in zip(
        data[n_train:], np.mean(ensemble_preds, axis=0)
    ):
        chat_scores = out[split].setdefault(row_idx, {})
        chat_scores[span_text] = round(float(max(prob, chat_scores.get(span_text, 0.0))), 5)
    return out


def select_by_threshold(split_scores, threshold):
    chosen = {}
    for row_idx, cand_map in split_scores.items():
        best_span = max(cand_map, key=cand_map.get)
        if cand_map[best_span] >= threshold:
            chosen[int(row_idx)] = best_span
    return chosen


def score_predictions(rows, predictions):
    """Считает F1 = 2C / (P + T) по каждой категории и итоговый macro-F1."""
    scores = []
    for vertical in VERTICALS:
        idxs = [i for i, r in enumerate(rows) if r["vertical"] == vertical]
        pred_count = sum(i in predictions for i in idxs)
        true_count = sum(rows[i]["target"] != "NONE" for i in idxs)
        exact_matches = sum(predictions.get(i) == rows[i]["target"] for i in idxs)
        f1 = 2 * exact_matches / (pred_count + true_count) if (pred_count + true_count) else 1.0
        scores.append(f1)
    return [*scores, sum(scores) / len(VERTICALS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="Путь к папке с train.csv, val.csv, test.csv")
    parser.add_argument(
        "--threshold", type=float, default=0.45, help="Порог вероятности на val.csv"
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    scores = train_and_predict(data_dir)
    val_rows = read_split(data_dir, "val")
    preds = select_by_threshold(scores["val"], args.threshold)
    metrics = score_predictions(val_rows, preds)
    print("Метод", *VERTICALS, "macro-F1", sep="\t")
    print(
        f"CatBoost >= {args.threshold:.2f}",
        *[f"{m:.6f}" for m in metrics],
        sep="\t",
    )


if __name__ == "__main__":
    main()
