"""Полное локальное воспроизведение решения и сборка answer.csv без внешних вызовов."""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from model import (
    VERTICALS,
    buyer_texts,
    parse_messages,
    read_split,
    resolve_data_dir,
    score_predictions,
    select_by_threshold,
    train_and_predict,
)

HERE = Path(__file__).resolve().parent
NEON_SPANS_PATH = HERE / "saved" / "neon_spans.json"
MANUAL_EDITS_PATH = HERE / "saved" / "manual_edits.json"
HEADER = ["chat_id", "target_price"]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def short_hash(chat_id, value):
    return hashlib.sha256(f"{chat_id}\t{value}".encode("utf-8")).hexdigest()[:8]


def verify_input_files(data_dir, expected_meta, check_hashes=True):
    """Проверяет структуру, размер и SHA-256 входных CSV перед применением позиций."""
    for split, meta in expected_meta.items():
        path = Path(data_dir) / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует входной файл: {path}")
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = list(reader.fieldnames or [])
            rows = list(reader)
        if cols != meta["columns"]:
            raise ValueError(
                f"Неверные колонки в {split}.csv: ожидались {meta['columns']}, получены {cols}"
            )
        if check_hashes:
            if len(rows) != meta["rows"]:
                raise ValueError(
                    f"Неверное число строк в {split}.csv: ожидалось {meta['rows']}, получено {len(rows)}"
                )
            digest = sha256_file(path)
            if digest != meta["sha256"]:
                raise ValueError(
                    f"Контрольная сумма {split}.csv ({digest}) не совпадает с ожидаемой "
                    f"({meta['sha256']}). Сохранённые позиции фрагментов привязаны к исходным файлам. "
                    f"Для запуска только локальной модели на других данных используйте --local-only --skip-hash-check."
                )


def load_neon_spans(rows, span_entries, split_name):
    """Восстанавливает прогнозы Neon по символьным позициям в репликах покупателя."""
    aligned = {}
    collapsed = {}
    for entry in span_entries:
        row_idx, msg_idx, start, end, expected_sha8 = entry
        if not (0 <= row_idx < len(rows)):
            raise IndexError(f"{split_name}: индекс строки {row_idx} вне диапазона")
        if row_idx in aligned:
            raise ValueError(f"{split_name}: дублирующийся индекс строки {row_idx}")
        messages = parse_messages(rows[row_idx])
        if not (0 <= msg_idx < len(messages)):
            raise IndexError(f"{split_name}[{row_idx}]: индекс сообщения {msg_idx} вне диапазона")
        msg = messages[msg_idx]
        if msg["side"] is not False:
            raise ValueError(f"{split_name}[{row_idx}]: позиция ссылается не на покупателя (side!=false)")
        text = msg["text"]
        if not (0 <= start < end <= len(text)):
            raise ValueError(f"{split_name}[{row_idx}]: некорректный срез [{start}:{end}]")
        span = text[start:end]
        if not span or span != span.strip():
            raise ValueError(f"{split_name}[{row_idx}]: пустая подстрока или краевые пробелы")
        actual_sha8 = short_hash(rows[row_idx]["chat_id"], span)
        if actual_sha8 != expected_sha8:
            raise ValueError(
                f"{split_name}[{row_idx}]: несовпадение контрольного хеша фрагмента "
                f"({actual_sha8} != {expected_sha8})"
            )
        aligned[row_idx] = span
        collapsed[row_idx] = re.sub(r"\s+", " ", span)
    return collapsed, aligned


def build_auto_combination(rows, local_scores, neon_aligned):
    """Строит автоматическую комбинацию локальной модели и сохранённых позиций Neon."""
    confident_local = select_by_threshold(local_scores, 0.65)
    combined = {**confident_local, **neon_aligned}
    for row_idx, span in list(combined.items()):
        # В сокращении «т.р.» разметка обычно сохраняет обе точки при наличии в реплике.
        if re.search(r"т\.\s*р$", span, re.IGNORECASE) and any(
            span + "." in text for text in buyer_texts(rows[row_idx])
        ):
            combined[row_idx] = span + "."
    return combined


def apply_manual_edits(test_rows, auto_predictions, manual_path):
    """Отдельным этапом применяет зафиксированные ручные правки к прогнозам на test.csv."""
    payload = json.loads(Path(manual_path).read_text(encoding="utf-8"))
    result = dict(auto_predictions)

    stages = [
        ("Этап 1 (первичный аудит расхождений)", payload["stage1_review"]),
        ("Этап 2 (правки Goods по проверке категорий)", payload["stage2_goods_v4"]),
    ]
    for stage_label, items in stages:
        for item in items:
            row_idx = item["row"]
            span_coords = item["span"]
            if span_coords is None:
                value = "NONE"
            else:
                msg_idx, start, end = span_coords
                messages = parse_messages(test_rows[row_idx])
                if messages[msg_idx]["side"] is not False:
                    raise ValueError(f"Ручная правка в строке {row_idx} ссылается не на side=false")
                value = messages[msg_idx]["text"][start:end]
            actual_sha8 = short_hash(test_rows[row_idx]["chat_id"], value)
            if actual_sha8 != item["sha8"]:
                raise ValueError(
                    f"Несовпадение хеша ручной правки ({stage_label}, строка {row_idx})"
                )
            if value == "NONE":
                result.pop(row_idx, None)
            else:
                result[row_idx] = value

    net_changes = sum(
        result.get(i, "NONE") != auto_predictions.get(i, "NONE")
        for i in range(len(test_rows))
    )
    print(
        f"Ручные правки применены отдельно: этап 1 = {len(payload['stage1_review'])}, "
        f"этап 2 (Goods) = {len(payload['stage2_goods_v4'])}, "
        f"итоговых отличий от автоматической комбинации = {net_changes}"
    )
    return result


def build_submission_rows(test_rows, predictions):
    """Проверяет ограничения формата ответа и формирует строки CSV."""
    chat_ids = [r["chat_id"] for r in test_rows]
    if len(chat_ids) != len(set(chat_ids)):
        raise ValueError("Обнаружены неуникальные chat_id в test.csv")

    table = []
    for i, row in enumerate(test_rows):
        value = predictions.get(i, "NONE")
        if not value or value != value.strip() or value.endswith("?"):
            raise ValueError(f"Недопустимый формат ответа в строке {i}: {value!r}")
        if value != "NONE" and not any(value in text for text in buyer_texts(row)):
            raise ValueError(f"Подстрока не найдена в репликах покупателя (строка {i})")
        table.append([row["chat_id"], value])
    return table


def write_and_verify_csv(output_path, expected_rows):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(expected_rows)

    with output_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader)
        actual_rows = list(reader)
    if header != HEADER or actual_rows != expected_rows:
        raise RuntimeError("Проверка записанного CSV не пройдена")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="Путь к папке с train.csv, val.csv, test.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "answer.csv",
        help="Путь для сохранения итогового answer.csv (по умолчанию ./answer.csv в папке проекта)",
    )
    parser.add_argument(
        "--auto-only",
        action="store_true",
        help="Сохранить результат автоматической комбинации без ручных правок",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Использовать только локальную модель CatBoost (порог 0.45) без сохранённых прогнозов Neon",
    )
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Пропустить проверку SHA-256 входных CSV (допустимо только вместе с --local-only)",
    )
    parser.add_argument(
        "--neon-spans", type=Path, help="Другие прогнозы Neon для режима --auto-only"
    )
    args = parser.parse_args()

    if args.auto_only and args.local_only:
        parser.error("Выберите только один режим.")
    if args.neon_spans and not args.auto_only:
        parser.error("Новые прогнозы требуют --auto-only, так как правки относятся к исходному запуску.")

    if args.skip_hash_check and not args.local_only:
        parser.error("Флаг --skip-hash-check разрешён только в режиме --local-only.")

    data_dir = resolve_data_dir(args.data_dir)
    if args.output.resolve() in {(data_dir / f"{split}.csv").resolve() for split in ("train", "val", "test")}:
        parser.error("Выходной файл совпадает с одним из исходных CSV.")
    neon_payload = json.loads((args.neon_spans or NEON_SPANS_PATH).read_text(encoding="utf-8"))
    verify_input_files(
        data_dir, neon_payload["inputs"], check_hashes=not args.skip_hash_check
    )

    local_scores = train_and_predict(data_dir)
    val_rows = read_split(data_dir, "val")
    test_rows = read_split(data_dir, "test")

    local_val = select_by_threshold(local_scores["val"], 0.45)
    local_test = select_by_threshold(local_scores["test"], 0.45)

    print("\nОценка на val.csv:")
    print("Метод", *VERTICALS, "macro-F1", sep="\t")
    print(
        "Локальная модель (CatBoost >= 0.45)",
        *[f"{s:.6f}" for s in score_predictions(val_rows, local_val)],
        sep="\t",
    )

    if args.local_only:
        final_test_preds = local_test
        mode_name = "только локальная модель (CatBoost >= 0.45)"
    else:
        neon_val_raw, neon_val_fixed = load_neon_spans(
            val_rows, neon_payload["val"], "val"
        )
        _neon_test_raw, neon_test_fixed = load_neon_spans(
            test_rows, neon_payload["test"], "test"
        )
        auto_val = build_auto_combination(val_rows, local_scores["val"], neon_val_fixed)

        for title, preds in (
            ("Neon High (сжатые пробелы)", neon_val_raw),
            ("Neon High (исходная подстрока)", neon_val_fixed),
            ("Автоматическая комбинация", auto_val),
        ):
            print(
                title,
                *[f"{s:.6f}" for s in score_predictions(val_rows, preds)],
                sep="\t",
            )

        auto_test = build_auto_combination(
            test_rows, local_scores["test"], neon_test_fixed
        )
        print(
            f"\nАвтоматическая комбинация на test.csv: {len(auto_test)} цен, "
            f"{len(test_rows) - len(auto_test)} NONE"
        )

        if args.auto_only:
            final_test_preds = auto_test
            mode_name = "автоматическая комбинация (без ручных правок)"
        else:
            final_test_preds = apply_manual_edits(
                test_rows, auto_test, MANUAL_EDITS_PATH
            )
            mode_name = "финальное решение (автоматическая комбинация + ручные правки v4)"

    submission = build_submission_rows(test_rows, final_test_preds)
    write_and_verify_csv(args.output, submission)

    by_vertical = Counter(
        row["vertical"]
        for row, (_, val) in zip(test_rows, submission)
        if val != "NONE"
    )
    total_prices = sum(by_vertical.values())
    digest = sha256_file(args.output)
    print(f"\nРежим сборки: {mode_name}")
    print(
        f"Записан и проверен файл: {args.output.name} "
        f"({len(submission)} строк, {total_prices} цен, {len(submission) - total_prices} NONE, "
        f"по категориям: {dict(by_vertical)})"
    )
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
