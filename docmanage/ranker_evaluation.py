from __future__ import annotations

from pathlib import Path

from .answer_candidates import save_answer_json
from .answer_ranking import MIN_COVERAGE, heuristic_order, select_answers
from .qa_evaluation import covers_any, measure_answer
from .ranker_inference import (
    CALIBRATION_FILE, THRESHOLDS, load_neural_ranker, neural_order, read_calibration, select_neural_answers,
)
from .ranker_records import load_ranker_data, load_ranker_split
from .tfidf_search import SearchError


def choose_threshold(dev: list[tuple[dict, list[dict]]]) -> tuple[float, list[dict]]:
    positive = sum(row["answerable"] for row, _ in dev)
    negative = len(dev) - positive
    if not dev or any(row["split"] != "dev" for row, _ in dev):
        raise SearchError("Для подбора порога нужны только вопросы dev.")
    if not positive or not negative:
        return 0.5, []
    metrics = []
    for threshold in THRESHOLDS:
        hits = empty = 0
        for row, ranked in dev:
            answer = select_neural_answers(ranked, threshold, 1)
            if row["answerable"]:
                hits += covers_any(answer, row["gold_answers"])
            else:
                empty += not answer
        hit, no_answer = hits / positive, empty / negative
        metrics.append({"threshold": threshold, "hit_at_1": hit, "no_answer_accuracy": no_answer,
                        "objective": 0.5 * (hit + no_answer)})
    chosen = max(metrics, key=lambda row: (
        row["objective"], row["no_answer_accuracy"], row["hit_at_1"], row["threshold"],
    ))
    return chosen["threshold"], metrics


def aggregate_answers(rows: list[tuple[dict, list[dict]]]) -> dict:
    positive, negative = [], []
    for question, answers in rows:
        metrics = measure_answer(answers, question["gold_answers"])
        (positive if question["answerable"] else negative).append(metrics)

    def average(group, key):
        return sum(row[key] for row in group) / len(group) if group else None

    return {
        "hit_at_1": average(positive, "hit_at_1"), "hit_at_3": average(positive, "hit_at_3"),
        "mrr_at_3": average(positive, "rr_at_3"), "exact_span_match": average(positive, "exact_span_match"),
        "span_f1": average(positive, "span_f1"), "no_answer_accuracy": average(negative, "empty"),
        "answerable_abstention_rate": average(positive, "empty"),
        "output_coverage": sum(not row["empty"] for row in positive + negative) / len(rows) if rows else None,
    }


def identify_neural_failure(question: dict, ranked: list[dict], answers: list[dict], threshold: float) -> str | None:
    gold = question["gold_answers"]
    if not question["answerable"]:
        return "false_positive" if answers else None
    if not covers_any(ranked, gold):
        return "candidate_extraction" if question["retrieval_gold_block"] else "retrieval"
    if not covers_any(answers, gold):
        eligible = [row for row in ranked if row["matched_terms"] and row["coverage"] >= MIN_COVERAGE]
        if not covers_any(eligible, gold):
            return "lexical_filter"
        if not covers_any([row for row in eligible if row["neural_score"] >= threshold], gold):
            return "threshold"
        if not covers_any(select_neural_answers(ranked, threshold, len(ranked)), gold):
            return "redundancy_filter"
        return "ranking"
    metrics = measure_answer(answers, gold)
    if not metrics["hit_at_1"]:
        return "ranking_at_1"
    if metrics["span_f1"] < 0.5:
        return "excessive_context"
    return None


def evaluate_answer_ranker(
    dataset: str | Path, checkpoint: str | Path, output: str | Path, *, device: str = "cpu",
) -> dict:
    data = load_ranker_data(dataset)
    ranker = load_neural_ranker(checkpoint, device=device, settings=data.meta["settings"])
    if ranker.dataset_id != data.meta["dataset_id"]:
        raise SearchError("Checkpoint обучен на другом датасете.")
    calibration_path = ranker.path.with_name(CALIBRATION_FILE)
    inputs = tuple((data.directory / name).resolve() for name in (*data.meta["file_hashes"], "dataset_meta.json"))
    protected = (*inputs, ranker.path, calibration_path)
    if Path(output).expanduser().resolve() in protected:
        raise SearchError("Нельзя записать отчёт поверх исходного файла.")
    dev_questions, dev_pairs = load_ranker_split(data, "dev")
    threshold, trials = choose_threshold([
        (row, neural_order(ranker, dev_pairs[row["question_id"]])) for row in dev_questions
    ])
    calibration = {
        "schema_version": 1, "split": "dev", "threshold": threshold,
        "checkpoint_sha256": ranker.sha256, "dataset_id": ranker.dataset_id, "settings": ranker.settings,
        "criterion": "mean_hit_at_1_and_no_answer_accuracy" if trials else "diagnostic_default",
        "trials": trials,
    }
    if calibration_path.exists():
        if read_calibration(ranker) != calibration:
            raise SearchError("Ранее сохранённый порог отличается от рассчитанного по dev.")
    else:
        save_answer_json(calibration, calibration_path, (*inputs, ranker.path))

    # Только после фиксации порога открываем фактический test.
    questions, pairs = load_ranker_split(data, "test")
    answerable = sum(row["answerable"] for row in questions)
    if not answerable or answerable == len(questions):
        raise SearchError("В test нужны вопросы с ответом и без ответа.")
    modes = ("retrieval", "heuristic", "neural")
    raw_cases, full_cases = ({name: [] for name in modes} for _ in range(2))
    per_question = []
    for row in questions:
        candidates = pairs[row["question_id"]]
        ranked = {"retrieval": candidates, "heuristic": heuristic_order(candidates),
                  "neural": neural_order(ranker, candidates)}
        raw = {name: ordered[:3] for name, ordered in ranked.items()}
        full = {name: select_answers(ranked[name]) for name in ("retrieval", "heuristic")}
        full["neural"] = select_neural_answers(ranked["neural"], threshold)
        for name in modes:
            raw_cases[name].append((row, raw[name]))
            full_cases[name].append((row, full[name]))
        per_question.append({
            **row, "candidates": ranked["neural"], "raw": raw, "full": full,
            "neural_failure": identify_neural_failure(row, ranked["neural"], full["neural"], threshold),
        })
    report = {
        "schema_version": 1, "dataset": data.meta["dataset"], "dataset_id": ranker.dataset_id,
        "split": "test", "source_count": len({row["source_id"] for row in questions}),
        "settings": ranker.settings, "checkpoint": str(ranker.path), "checkpoint_sha256": ranker.sha256,
        "top_answers": 3, "min_coverage": MIN_COVERAGE, "calibration": calibration,
        "answerable": answerable, "unanswerable": len(questions) - answerable,
        "candidate_recall": sum(row["positive_count"] > 0 for row in questions if row["answerable"]) / answerable,
        "raw": {name: aggregate_answers(raw_cases[name]) for name in modes},
        "full": {name: aggregate_answers(full_cases[name]) for name in modes},
        "questions": per_question,
        "limitations": ["Учебный корпус; проверка не доказывает качество на новых реальных документах.",
                        "Sigmoid score используется для отбора, а не как вероятность правильности."],
    }
    save_answer_json(report, output, protected)
    return report
