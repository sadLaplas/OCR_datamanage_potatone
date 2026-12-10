from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

from .text_blocks import BlockGroupingError, group_page_blocks
from .page_structure import PageStructureError
from .text_chunking import prepare_page_text
from .search import search_page_chunks
from .search_corpus import SearchCorpusError
from .search_evaluation import evaluate_search
from .qa_evaluation import evaluate_qa
from .question_answering import answer_question
from .ranker_data import prepare_ranker_dataset
from .ranker_training import train_answer_ranker
from .ranker_evaluation import evaluate_answer_ranker
from .document_collection import prepare_collection, prepare_document
from .collection_search import search_collection
from .collection_qa import answer_collection
from .collection_evaluation import evaluate_collection
from .tfidf_search import SearchError

from .config import AppConfig, ConfigError, load_config, prepare_directories
from .documents import (
    DocumentRegistrationError,
    RegisteredDocument,
    register_documents,
)
from .image_ingestion import (
    ImageIngestionError,
    ImageIngestionResult,
    ingest_image,
)
from .image_preprocessing import (
    ImagePreprocessError,
    ImagePreprocessResult,
    preprocess_image,
)
from .line_extraction import (
    LineExtractionError,
    LineExtractionParams,
    LineExtractionResult,
    extract_page_lines,
)
from .logger import setup_logging
from .ocr_dataset_generation import (
    OcrDatasetError,
    OcrDatasetResult,
    generate_ocr_dataset,
)
from .ocr_model import OcrModelCheckResult, OcrModelError, run_ocr_model_check
from .ocr_inference import (
    OcrInferenceError,
    OcrInferenceResult,
    run_ocr_line_inference,
)
from .ocr_line_check import (
    LineCheckResult,
    OcrLineCheckError,
    run_line_folder_check,
)
from .page_ocr import PageOcrError, PageOcrResult, run_page_ocr_from_manifest
from .page_image_ocr import (
    PageImageOcrError,
    PageImageOcrResult,
    run_page_image_ocr,
)
from .ocr_training import (
    OcrTrainingConfig,
    OcrTrainingError,
    OcrTrainingResult,
    run_ocr_training,
)
from .pdf_ingestion import PdfIngestionError, PdfIngestionResult, ingest_pdf


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        logger = setup_logging(config.log_level)
        if args.command == "evaluate-collection":
            report = evaluate_collection(args.collection, args.annotations, args.output, checkpoint=args.checkpoint,
                                         training_data=args.training_data, device=args.device)
            result = report["splits"]["test"]
            print(f"Test: {result['question_count']} вопросов, {result['answerable_in_scope']} с ответом в области.")
            if report["neural_transfer"] is not None:
                print(report["neural_transfer"]["notice"])
            for name, stats in result["search"].items():
                print(f"{name}: поиск MRR@5 {stats['mrr_at_5']}")
            for name, stats in result["qa"]["full"].items():
                print(f"{name}: QA MRR@3 {stats['mrr_at_3']}; проверено цитат {stats['citation_count']}, "
                      f"ошибок цитирования {stats['bad_citations']}, вне области {stats['outside_count']}.")
            print(f"Отчёт сохранён: {args.output}")
            return 0
        if args.command == "prepare-document":
            report = prepare_document(args.spec, args.output, registry=config.manifest_path)
            print(f"Документ: {report['document_name']}. Подготовлено страниц: {report['prepared_page_count']}.")
            if report["unprepared_page_count"]:
                print(f"Не подготовлено страниц: {report['unprepared_page_count']}.")
            print(f"Манифест сохранён: {args.output}")
            return 0
        if args.command == "prepare-collection":
            report = prepare_collection(args.document, args.output, collection_id=args.id, collection_name=args.name)
            print(f"Документов в коллекции: {report['document_count']}. Манифест сохранён: {args.output}")
            return 0
        if args.command == "evaluate-answer-ranker":
            report = evaluate_answer_ranker(args.dataset, args.checkpoint, args.output, device=args.device)
            label = "Порог подбран на dev" if report["calibration"]["trials"] else "Порог без настройки"
            print(f"{label}: {report['calibration']['threshold']:.2f}")
            print(f"Test: {report['answerable']} с ответом, {report['unanswerable']} без ответа.")
            for label, key in (("Чистое ранжирование", "raw"), ("Полная выдача", "full")):
                print(label)
                for ranker, metrics in report[key].items():
                    print(f"  {ranker}: Hit@1 {metrics['hit_at_1']:.3f}, MRR@3 {metrics['mrr_at_3']:.3f}, "
                          f"Span F1 {metrics['span_f1']:.3f}, отказ без ответа {metrics['no_answer_accuracy']:.3f}")
            print(f"Отчёт сохранён: {args.output}")
            return 0
        if args.command == "train-answer-ranker":
            report = train_answer_ranker(
                args.dataset, args.output, device=args.device, epochs=args.epochs, batch_size=args.batch_size,
                learning_rate=args.learning_rate, patience=args.patience, seed=args.seed, progress=not args.no_progress,
            )
            print(f"Лучшая эпоха: {report['best']['epoch']}; dev MRR@3: {report['best']['dev_mrr_at_3']:.4f}")
            print(f"Checkpoint и история сохранены: {args.output}")
            return 0
        if args.command == "prepare-ranker-dataset":
            try:
                seed, top_k = int(args.seed), int(args.top_k)
            except ValueError as error:
                raise SearchError("Seed и число фрагментов должны быть целыми.") from error
            meta = prepare_ranker_dataset(args.manifest, args.output, seed=seed, algorithm=args.algorithm,
                                          tokenizer=args.tokenizer, top_k=top_k)
            for split, stats in meta["stats"].items():
                print(f"{split}: вопросов {stats['questions']}, пар {stats['pairs']}, "
                      f"положительных {stats['positive']}, сложных отрицательных {stats['hard_negatives']}.")
            print(f"Датасет сохранён: {args.output}")
            return 0
        if args.command == "ask":
            try:
                top_k, top_answers = int(args.top_k), int(args.top_answers)
            except ValueError as error:
                raise SearchError("Число фрагментов и ответов должно быть целым.") from error
            options = {"top_k": top_k, "top_answers": top_answers, "algorithm": args.algorithm,
                       "tokenizer": args.tokenizer, "output": args.output, "ranker": args.ranker,
                       "ranker_checkpoint": args.ranker_checkpoint, "ranker_device": args.ranker_device}
            if args.collection is not None:
                if args.structure is not None:
                    raise SearchError("--structure используется только с --chunks.")
                report = answer_collection(
                    args.collection, args.question, document_ids=args.document,
                    page_keys=[tuple(pair) for pair in args.page], **options,
                )
                print(f"Подготовленных страниц в области: {report['scope']['selected_page_count']}.")
                for doc in report["scope"]["documents"]:
                    if doc["unprepared_page_count"]:
                        print(f"{doc['document_name']}: не подготовлено страниц {doc['unprepared_page_count']}.")
                for warning in report["warnings"]:
                    print(warning)
            else:
                if args.document or args.page:
                    raise SearchError("Фильтры документов и страниц работают только с коллекцией.")
                report = answer_question(args.chunks, args.question, structure=args.structure, **options)
            print(f"Вопрос: {report['question']}")
            print(f"Алгоритм поиска: {'BM25' if report['retrieval']['algorithm'] == 'bm25' else 'TF-IDF'}")
            print(f"Найдено фрагментов: {report['retrieval']['result_count']}. Кандидатов: {report['candidate_count']}.")
            if not report["answers"]:
                if report["reason"] == "no_informative_terms":
                    print("В вопросе нет информативных слов.")
                elif args.collection is not None:
                    print("В подготовленных страницах не найден подходящий фрагмент для ответа.")
                else:
                    print("Не удалось найти достаточно подходящий фрагмент для ответа.")
            for item in report["answers"]:
                print(f"{item['rank']}. {item['text']}")
                score = (f"оценка нейросети: {item['neural_score']:.4f}" if "neural_score" in item
                         else f"оценка релевантности: {item['final_score']:.4f}")
                print(f"   Блок: {item['block_id']}; границы: [{item['start_char']}, {item['end_char']}); "
                      f"{score}")
                if "citation" in item:
                    citation = item["citation"]
                    number = citation["page_number"] if citation["page_number"] is not None else "номер неизвестен"
                    print(f"   [{citation['citation_id']}] {citation['document_name']}, "
                          f"стр. {number} ({citation['page_id']}).")
                if item["line_ids"]:
                    print(f"   Строки: {', '.join(item['line_ids'])}")
            if args.output is not None:
                print(f"Результат сохранён: {args.output}")
            return 0
        if args.command == "evaluate-qa":
            report = evaluate_qa(args.chunks, args.questions, structure=args.structure, output=args.output)
            print(f"Проверено вопросов: {report['question_count']}")
            for split, result in report["splits"].items():
                print(f"Набор: {split}")
                for mode in ("baseline", "reranked", "full"):
                    metrics = result["metrics"][mode]
                    print(f"  {mode}: Hit Rate@3 {metrics['hit_rate_at_3']:.3f}, "
                          f"MRR@3 {metrics['mrr_at_3']:.3f}, Span F1 {metrics['span_f1']:.3f}")
            print(f"Отчёт сохранён: {args.output}")
            return 0
        if args.command == "evaluate-search":
            report = evaluate_search(args.chunks, args.queries, args.output)
            print(f"Проверено запросов: {report['query_count']}")
            for split in ("dev", "test"):
                print(f"Набор: {split}")
                for item in report["configurations"]:
                    metrics = item["splits"][split]["metrics"]["5"]
                    print(f"{item['algorithm'].upper()} + {item['tokenizer']}: "
                          f"Hit Rate@5 {metrics['hit_rate']:.3f}, MRR@5 {metrics['mrr']:.3f}, "
                          f"Precision@5 {metrics['precision']:.3f}, Recall@5 {metrics['recall']:.3f}")
            print(f"Отчёт сохранён: {args.output}")
            return 0
        if args.command == "search":
            try:
                top_k = int(args.top_k)
            except ValueError as error:
                raise SearchError("Число результатов должно быть целым и больше нуля.") from error
            if args.algorithm != "bm25" and (args.k1 is not None or args.b is not None):
                raise SearchError("Параметры k1 и b используются только для BM25.")
            parameters = {}
            for name in ("k1", "b"):
                value = getattr(args, name)
                if value is not None:
                    try:
                        parameters[name] = float(value)
                    except ValueError as error:
                        raise SearchError(f"Параметр {name} должен быть числом.") from error
            if args.collection is not None:
                report = search_collection(
                    args.collection, args.query, top_k, args.output,
                    document_ids=args.document, page_keys=[tuple(pair) for pair in args.page],
                    algorithm=args.algorithm, tokenizer=args.tokenizer, **parameters,
                )
                print(f"Документов в области поиска: {report['selected_document_count']}. "
                      f"Подготовленных страниц: {report['selected_page_count']}.")
                for doc in report["documents"]:
                    if doc["unprepared_page_count"]:
                        print(f"{doc['document_name']}: не подготовлено страниц {doc['unprepared_page_count']}.")
                for warning in report["warnings"]:
                    print(warning)
            else:
                if args.document or args.page:
                    raise SearchError("Фильтры документов и страниц работают только с коллекцией.")
                report = search_page_chunks(
                    args.chunks, args.query, top_k, args.output,
                    algorithm=args.algorithm, tokenizer=args.tokenizer, **parameters,
                )
            is_bm25 = report["algorithm"] == "bm25"
            print("Алгоритм: BM25" if is_bm25 else "Алгоритм: TF-IDF")
            print(f"Обработка текста: {report['tokenizer']}")
            print(f"Фрагментов в файле: {report['corpus_chunk_count']}")
            print(f"Фрагментов для поиска: {report['indexed_chunk_count']}")
            print(f"Запрос: {report['query']}")
            if not report["indexed_chunk_count"]:
                print("В файле нет фрагментов со словами или числами.")
            if not report["results"]:
                print("В подготовленных страницах нет подходящих фрагментов." if args.collection
                      else "Подходящие фрагменты не найдены.")
            else:
                print(f"Найдено результатов: {report['result_count']}")
            for item in report["results"]:
                label = "Оценка BM25" if is_bm25 else "Сходство"
                print(f"{item['rank']}. {label}: {item['score']:.4f}")
                if args.collection:
                    number = item["page_number"] if item["page_number"] is not None else "номер неизвестен"
                    print(f"   {item['document_name']} ({item['document_id']}), страница {number} ({item['page_id']})")
                print(f"   Фрагмент: {item['chunk_id']}; блок: {item['block_id']}")
                print(f"   Текст: {item['text']}")
            if args.output is not None:
                print(f"Результаты сохранены: {args.output}")
            return 0
        directory_statuses = prepare_directories(config)
        if args.command == "prepare-page-text":
            structure_path, chunks_path, block_count, chunk_count = prepare_page_text(
                args.page_text, args.page_blocks, args.output, args.max_chars
            )
            print(f"Найдено блоков: {block_count}")
            print(f"Получено фрагментов: {chunk_count}")
            print(f"Сохранил структуру страницы: {structure_path}")
            print(f"Сохранил фрагменты: {chunks_path}")
            print("Готово.")
            return 0
        if args.command == "group-blocks":
            result_path = group_page_blocks(args.page_text, args.output, args.gap_factor)
            print(f"Сохранил блоки: {result_path}")
            print("Готово.")
            return 0
        if args.command == "register":
            registered_documents, manifest_path = register_documents(config, args.paths)
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "ingest-pdf":
            pdf_result = ingest_pdf(config, args.source)
            registered_documents = []
            manifest_path = config.manifest_path
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "ingest-image":
            image_result = ingest_image(config, args.source)
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "preprocess-image":
            preprocess_result = preprocess_image(config, args.source)
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "extract-lines":
            line_extraction_result = extract_page_lines(
                config,
                source=args.image,
                output_dir=args.output,
                params=LineExtractionParams(
                    min_line_height=args.min_line_height,
                    padding=args.padding,
                    threshold=args.threshold,
                ),
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "ocr-page-lines":
            page_ocr_result = run_page_ocr_from_manifest(
                manifest_path=args.manifest,
                checkpoint_path=args.checkpoint,
                output_dir=args.output,
                device_name=args.device,
                show_progress=not args.no_progress,
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_image_ocr_result = None
        elif args.command == "ocr-page-image":
            page_image_ocr_result = run_page_image_ocr(
                config,
                image_path=args.image,
                checkpoint_path=args.checkpoint,
                output_dir=args.output,
                line_params=LineExtractionParams(
                    min_line_height=args.min_line_height,
                    padding=args.padding,
                    threshold=args.threshold,
                ),
                device_name=args.device,
                show_progress=not args.no_progress,
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
        elif args.command == "generate-ocr-data":
            dataset_result = generate_ocr_dataset(
                config,
                output_dir=args.output,
                count=args.count,
                val_ratio=args.val_ratio,
                seed=args.seed,
                demo=args.demo,
                mode=args.mode,
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "check-ocr-model":
            model_check_result = run_ocr_model_check(
                config,
                dataset_path=args.dataset,
                split=args.split,
                batch_size=args.batch_size,
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "train-ocr":
            training_result = run_ocr_training(
                config,
                dataset_path=args.dataset,
                output_dir=args.output,
                training_config=OcrTrainingConfig(
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    device=args.device,
                    demo=args.demo,
                    seed=args.seed,
                    example_limit=args.examples,
                    show_progress=not args.no_progress,
                ),
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "ocr-infer-line":
            inference_result = run_ocr_line_inference(
                image_path=args.image,
                checkpoint_path=args.checkpoint,
                output_path=args.output,
                device_name=args.device,
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        elif args.command == "check-ocr-lines":
            line_check_result = run_line_folder_check(
                images_dir=args.images,
                checkpoint_path=args.checkpoint,
                output_path=args.output,
                ground_truth_path=args.ground_truth,
                device_name=args.device,
            )
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
        else:
            registered_documents = []
            manifest_path = config.manifest_path
            pdf_result = None
            image_result = None
            preprocess_result = None
            dataset_result = None
            model_check_result = None
            training_result = None
            inference_result = None
            line_check_result = None
            line_extraction_result = None
            page_ocr_result = None
            page_image_ocr_result = None
    except (SearchCorpusError, SearchError) as error:
        print(f"Не получилось выполнить поиск: {error}", file=sys.stderr)
        return 1
    except PageStructureError as error:
        print(f"Не получилось подготовить текст страницы: {error}", file=sys.stderr)
        return 1
    except BlockGroupingError as error:
        print(f"Не получилось объединить строки: {error}", file=sys.stderr)
        return 1
    except ConfigError as error:
        print(f"Проблема с конфигом: {error}", file=sys.stderr)
        return 1
    except DocumentRegistrationError as error:
        print(f"Не получилось добавить файл: {error}", file=sys.stderr)
        return 1
    except PdfIngestionError as error:
        print(f"Не получилось прочитать PDF: {error}", file=sys.stderr)
        return 1
    except ImageIngestionError as error:
        print(f"Не получилось обработать картинку: {error}", file=sys.stderr)
        return 1
    except ImagePreprocessError as error:
        print(f"Не получилось подготовить картинку: {error}", file=sys.stderr)
        return 1
    except LineExtractionError as error:
        print(f"Не получилось выделить строки: {error}", file=sys.stderr)
        return 1
    except OcrDatasetError as error:
        print(f"Не получилось собрать датасет: {error}", file=sys.stderr)
        return 1
    except OcrModelError as error:
        print(f"Не получилось проверить модель: {error}", file=sys.stderr)
        return 1
    except OcrTrainingError as error:
        print(f"Не получилось запустить обучение: {error}", file=sys.stderr)
        return 1
    except OcrInferenceError as error:
        print(f"Не получилось распознать строку: {error}", file=sys.stderr)
        return 1
    except OcrLineCheckError as error:
        print(f"Не получилось проверить строки: {error}", file=sys.stderr)
        return 1
    except PageOcrError as error:
        print(f"Не получилось распознать страницу: {error}", file=sys.stderr)
        return 1
    except PageImageOcrError as error:
        print(f"Не получилось обработать страницу: {error}", file=sys.stderr)
        return 1

    if args.command == "register":
        logger.info("Файлы добавлены.")
        print(render_registration_report(registered_documents, manifest_path))
    elif args.command == "ingest-pdf":
        logger.info("PDF готов.")
        print(render_pdf_ingestion_report(pdf_result))
    elif args.command == "ingest-image":
        logger.info("Картинка готова.")
        print(render_image_ingestion_report(image_result))
    elif args.command == "preprocess-image":
        logger.info("Обработка завершена.")
        print(render_preprocess_report(preprocess_result))
    elif args.command == "extract-lines":
        logger.info("Строки выделены.")
        print(render_line_extraction_report(line_extraction_result))
    elif args.command == "ocr-page-lines":
        logger.info("Страница распознана.")
        print(render_page_ocr_report(page_ocr_result))
    elif args.command == "ocr-page-image":
        logger.info("Страница обработана.")
        print(render_page_image_ocr_report(page_image_ocr_result))
    elif args.command == "generate-ocr-data":
        logger.info("Готово.")
        print(render_dataset_report(dataset_result))
    elif args.command == "check-ocr-model":
        logger.info("Проверка готова.")
        print(render_model_check_report(model_check_result))
    elif args.command == "train-ocr":
        logger.info("Обучение завершено.")
        print(render_training_report(training_result))
    elif args.command == "ocr-infer-line":
        logger.info("Распознавание завершено.")
        print(render_inference_report(inference_result))
    elif args.command == "check-ocr-lines":
        logger.info("Проверка строк завершена.")
        print(render_line_check_report(line_check_result))
    else:
        logger.info("Все ок.")
        print(render_report(config, directory_statuses))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docmanage",
        description="Показывает состояние проекта и работает с файлами.",
    )
    parser.add_argument(
        "--config",
        default="configs/base.yaml",
        help="Путь к YAML-конфигурации.",
    )
    subparsers = parser.add_subparsers(dest="command")
    collection_eval = subparsers.add_parser("evaluate-collection", help="Сравнить поиск и ответы по размеченной коллекции.")
    collection_eval.add_argument("--collection", required=True, help="Путь к collection_manifest.json.")
    collection_eval.add_argument("--annotations", required=True, help="Путь к разметке запросов и ответов.")
    collection_eval.add_argument("--output", required=True, help="Путь к новому JSON-отчёту.")
    collection_eval.add_argument("--checkpoint", help="Checkpoint прошлого этапа для проверки переноса.")
    collection_eval.add_argument("--training-data", help="Папка прежнего обучения для проверки пересечений.")
    collection_eval.add_argument("--device", default="cpu", help="Устройство для neural: cpu, cuda или mps.")
    document_parser = subparsers.add_parser("prepare-document", help="Связать готовые страницы с документом.")
    document_parser.add_argument("--spec", required=True, help="JSON со сведениями о документе и списком страниц.")
    document_parser.add_argument("--output", required=True, help="Куда сохранить document_manifest.json.")
    collection_parser = subparsers.add_parser("prepare-collection", help="Собрать коллекцию готовых документов.")
    collection_parser.add_argument("--document", action="append", default=[], help="Путь к манифесту документа. Можно повторять.")
    collection_parser.add_argument("--id", default="collection", help="Идентификатор коллекции.")
    collection_parser.add_argument("--name", default="Коллекция документов", help="Название коллекции.")
    collection_parser.add_argument("--output", required=True, help="Куда сохранить collection_manifest.json.")
    ranker_eval_parser = subparsers.add_parser("evaluate-answer-ranker", help="Подобрать порог на dev и проверить модель на test.")
    ranker_eval_parser.add_argument("--dataset", required=True, help="Папка подготовленного датасета (dev и test).")
    ranker_eval_parser.add_argument("--checkpoint", required=True, help="Путь к лучшим весам ранжировщика.")
    ranker_eval_parser.add_argument("--output", required=True, help="Путь к новому JSON-отчёту.")
    ranker_eval_parser.add_argument("--device", default="cpu", help="Устройство: cpu, cuda или mps.")
    ranker_train_parser = subparsers.add_parser("train-answer-ranker", help="Обучить модель ранжирования ответов.")
    ranker_train_parser.add_argument("--dataset", required=True, help="Папка подготовленного датасета (train и dev).")
    ranker_train_parser.add_argument("--output", required=True, help="Новая папка для checkpoint и истории.")
    ranker_train_parser.add_argument("--device", default="cpu", help="Устройство: cpu, cuda или mps.")
    ranker_train_parser.add_argument("--epochs", type=int, default=30, help="Максимальное число эпох.")
    ranker_train_parser.add_argument("--batch-size", type=int, default=8, help="Число вопросов в батче.")
    ranker_train_parser.add_argument("--learning-rate", type=float, default=0.001, help="Скорость обучения.")
    ranker_train_parser.add_argument("--patience", type=int, default=5, help="Сколько эпох ждать улучшения.")
    ranker_train_parser.add_argument("--seed", type=int, default=42, help="Seed для обучения.")
    ranker_train_parser.add_argument("--no-progress", action="store_true", help="Не показывать прогресс по эпохам.")
    ranker_data_parser = subparsers.add_parser("prepare-ranker-dataset", help="Подготовить пары вопрос–кандидат.")
    ranker_data_parser.add_argument("--manifest", required=True, help="Путь к корпусу с размеченными вопросами.")
    ranker_data_parser.add_argument("--output", required=True, help="Новая папка для датасета.")
    ranker_data_parser.add_argument("--seed", default="42", help="Seed для разбиения по группам.")
    ranker_data_parser.add_argument("--algorithm", default="tfidf", help="Алгоритм поиска: tfidf или bm25.")
    ranker_data_parser.add_argument("--tokenizer", default="basic", help="Обработка текста: basic или stem.")
    ranker_data_parser.add_argument("--top-k", default="5", help="Сколько фрагментов искать.")
    ask_parser = subparsers.add_parser("ask", help="Найти в тексте возможные ответы на вопрос.")
    ask_source = ask_parser.add_mutually_exclusive_group(required=True)
    ask_source.add_argument("--chunks", help="Путь к page_chunks.json.")
    ask_source.add_argument("--collection", help="Путь к collection_manifest.json.")
    ask_parser.add_argument("--document", action="append", default=[], help="ID документа. Можно повторять.")
    ask_parser.add_argument("--page", action="append", nargs=2, default=[], metavar=("DOC_ID", "PAGE_ID"),
                            help="ID документа и страницы. Можно повторять.")
    ask_parser.add_argument("--structure", help="Путь к page_structure.json, если его нет в метаданных фрагментов.")
    ask_parser.add_argument("--question", required=True, help="Вопрос к тексту страницы.")
    ask_parser.add_argument("--top-k", default="5", help="Сколько фрагментов искать.")
    ask_parser.add_argument("--top-answers", default="3", help="Сколько ответов показать.")
    ask_parser.add_argument("--algorithm", default="tfidf", help="Алгоритм: tfidf или bm25.")
    ask_parser.add_argument("--tokenizer", default="basic", help="Обработка текста: basic или stem.")
    ask_parser.add_argument("--output", help="Куда сохранить JSON с результатом.")
    ask_parser.add_argument("--ranker", default="heuristic", help="Ранжировщик: heuristic или neural.")
    ask_parser.add_argument("--ranker-checkpoint", help="Путь к checkpoint для режима neural.")
    ask_parser.add_argument("--ranker-device", default="cpu", help="Устройство для neural: cpu, cuda или mps.")
    qa_parser = subparsers.add_parser("evaluate-qa", help="Проверить извлечение ответов на размеченных вопросах.")
    qa_parser.add_argument("--chunks", required=True, help="Путь к page_chunks.json.")
    qa_parser.add_argument("--structure", help="Путь к page_structure.json.")
    qa_parser.add_argument("--questions", required=True, help="Путь к JSON с размеченными вопросами.")
    qa_parser.add_argument("--output", default="qa_evaluation.json", help="Куда сохранить отчёт.")
    search_parser = subparsers.add_parser("search", help="Найти текстовые фрагменты по словам запроса.")
    search_source = search_parser.add_mutually_exclusive_group(required=True)
    search_source.add_argument("--chunks", help="Путь к page_chunks.json.")
    search_source.add_argument("--collection", help="Путь к collection_manifest.json.")
    search_parser.add_argument("--document", action="append", default=[], help="ID документа. Можно повторять.")
    search_parser.add_argument("--page", action="append", nargs=2, default=[], metavar=("DOC_ID", "PAGE_ID"),
                               help="ID документа и страницы. Можно повторять.")
    search_parser.add_argument("--query", required=True, help="Слова для поиска.")
    search_parser.add_argument("--top-k", default="5", help="Максимальное число результатов.")
    search_parser.add_argument("--output", help="Путь для сохранения результатов в JSON.")
    search_parser.add_argument("--algorithm", default="tfidf", help="Алгоритм: tfidf или bm25 (по умолчанию tfidf).")
    search_parser.add_argument("--tokenizer", default="basic", help="Обработка текста: basic или stem (по умолчанию basic).")
    search_parser.add_argument("--k1", help="Влияние повторений слова в BM25 (по умолчанию 1.5).")
    search_parser.add_argument("--b", help="Влияние длины фрагмента в BM25 (по умолчанию 0.75).")
    evaluation_parser = subparsers.add_parser("evaluate-search", help="Сравнить поиск на размеченных запросах.")
    evaluation_parser.add_argument("--chunks", required=True, help="Путь к page_chunks.json.")
    evaluation_parser.add_argument("--queries", required=True, help="Путь к JSON с разметкой запросов.")
    evaluation_parser.add_argument("--output", default="search_comparison.json", help="Путь к JSON-отчёту.")
    prepare_parser = subparsers.add_parser(
        "prepare-page-text", help="Собрать структуру страницы и разделить текст на фрагменты."
    )
    prepare_parser.add_argument("--page-text", required=True, help="Путь к page_text.json.")
    prepare_parser.add_argument("--page-blocks", required=True, help="Путь к page_blocks.json.")
    prepare_parser.add_argument("--output", help="Папка для структуры и фрагментов.")
    prepare_parser.add_argument("--max-chars", type=int, default=500, help="Максимальное число символов во фрагменте.")
    blocks_parser = subparsers.add_parser("group-blocks", help="Объединить OCR-строки в текстовые блоки.")
    blocks_parser.add_argument("page_text", help="Путь к page_text.json.")
    blocks_parser.add_argument("--output", help="Папка для page_blocks.json.")
    blocks_parser.add_argument("--gap-factor", type=float, default=0.7, help="Допустимый зазор в долях средней высоты соседних строк.")
    register_parser = subparsers.add_parser(
        "register",
        help="Добавляет файлы в manifest.",
    )
    register_parser.add_argument(
        "paths",
        nargs="*",
        help="Пути к файлам для регистрации.",
    )
    ingest_pdf_parser = subparsers.add_parser(
        "ingest-pdf",
        help="Читает PDF и сохраняет страницы.",
    )
    ingest_pdf_parser.add_argument(
        "source",
        help="Путь к PDF или document_id зарегистрированного PDF.",
    )
    ingest_image_parser = subparsers.add_parser(
        "ingest-image",
        help="Читает картинку и сохраняет страницу.",
    )
    ingest_image_parser.add_argument(
        "source",
        help="Путь к PNG/JPG/JPEG или document_id зарегистрированного изображения.",
    )
    preprocess_image_parser = subparsers.add_parser(
        "preprocess-image",
        help="Готовит картинку и сохраняет результат.",
    )
    preprocess_image_parser.add_argument(
        "source",
        help="Путь к картинке или document_id зарегистрированного изображения.",
    )
    extract_lines_parser = subparsers.add_parser(
        "extract-lines",
        help="Вырезать строки из одной страницы.",
    )
    extract_lines_parser.add_argument(
        "image",
        help="Путь к PNG/JPG/JPEG с одной страницей.",
    )
    extract_lines_parser.add_argument(
        "--output",
        default=None,
        help="Куда сохранить строки.",
    )
    extract_lines_parser.add_argument(
        "--min-line-height",
        type=int,
        default=6,
        help="Минимальная высота строки.",
    )
    extract_lines_parser.add_argument(
        "--padding",
        type=int,
        default=4,
        help="Отступ вокруг строки.",
    )
    extract_lines_parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="Порог бинаризации от 0 до 255.",
    )
    page_ocr_parser = subparsers.add_parser(
        "ocr-page-lines",
        help="Распознать строки из line_manifest.",
    )
    page_ocr_parser.add_argument(
        "--manifest",
        required=True,
        help="Путь к line_manifest.json.",
    )
    page_ocr_parser.add_argument(
        "--checkpoint",
        required=True,
        help="Путь к checkpoint.",
    )
    page_ocr_parser.add_argument(
        "--output",
        default=None,
        help="Куда сохранить page_text.",
    )
    page_ocr_parser.add_argument(
        "--device",
        default="cpu",
        help="Устройство: cpu, cuda, mps или auto.",
    )
    page_ocr_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Не показывать progress bar.",
    )
    page_image_ocr_parser = subparsers.add_parser(
        "ocr-page-image",
        help="Выделить строки и распознать одну страницу.",
    )
    page_image_ocr_parser.add_argument(
        "image",
        help="Путь к PNG/JPG/JPEG с одной страницей.",
    )
    page_image_ocr_parser.add_argument(
        "--checkpoint",
        required=True,
        help="Путь к checkpoint.",
    )
    page_image_ocr_parser.add_argument(
        "--output",
        default=None,
        help="Куда сохранить результат.",
    )
    page_image_ocr_parser.add_argument(
        "--min-line-height",
        type=int,
        default=6,
        help="Минимальная высота строки.",
    )
    page_image_ocr_parser.add_argument(
        "--padding",
        type=int,
        default=4,
        help="Отступ вокруг строки.",
    )
    page_image_ocr_parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="Порог бинаризации от 0 до 255.",
    )
    page_image_ocr_parser.add_argument(
        "--device",
        default="cpu",
        help="Устройство: cpu, cuda, mps или auto.",
    )
    page_image_ocr_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Не показывать progress bar.",
    )
    generate_dataset_parser = subparsers.add_parser(
        "generate-ocr-data",
        help="Делает маленький OCR датасет из строк.",
    )
    generate_dataset_parser.add_argument(
        "--output",
        default=None,
        help="Куда сохранить датасет.",
    )
    generate_dataset_parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="Сколько примеров",
    )
    generate_dataset_parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Доля для val.",
    )
    generate_dataset_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Сид для генерации.",
    )
    generate_dataset_parser.add_argument(
        "--demo",
        action="store_true",
        help="Сделать маленький demo",
    )
    generate_dataset_parser.add_argument(
        "--mode",
        choices=("clean", "realistic"),
        default="clean",
        help="Режим генерации строк.",
    )
    check_model_parser = subparsers.add_parser(
        "check-ocr-model",
        help="Проверить OCR-модель на одном батче.",
    )
    check_model_parser.add_argument(
        "--dataset",
        default=None,
        help="Путь к OCR датасету.",
    )
    check_model_parser.add_argument(
        "--split",
        default="train",
        choices=("train", "val"),
        help="Какой split взять.",
    )
    check_model_parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Размер батча для проверки.",
    )
    train_parser = subparsers.add_parser(
        "train-ocr",
        help="Обучить OCR-модель.",
    )
    train_parser.add_argument(
        "--dataset",
        default=None,
        help="Путь к OCR датасету.",
    )
    train_parser.add_argument(
        "--output",
        default=None,
        help="Куда сохранить чекпоинт и историю.",
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Сколько эпох запускать.",
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Размер батча.",
    )
    train_parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate.",
    )
    train_parser.add_argument(
        "--device",
        default="cpu",
        help="Устройство: cpu, cuda, mps или auto.",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed для обучения.",
    )
    train_parser.add_argument(
        "--demo",
        action="store_true",
        help="Сделать короткий demo-run.",
    )
    train_parser.add_argument(
        "--examples",
        type=int,
        default=10,
        help="Сколько примеров сохранить после проверки.",
    )
    train_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Не показывать progress bar.",
    )
    infer_parser = subparsers.add_parser(
        "ocr-infer-line",
        help="Распознать одно изображение строки.",
    )
    infer_parser.add_argument(
        "--image",
        required=True,
        help="Путь к изображению строки.",
    )
    infer_parser.add_argument(
        "--checkpoint",
        required=True,
        help="Путь к checkpoint.",
    )
    infer_parser.add_argument(
        "--output",
        default=None,
        help="Куда сохранить JSON с результатом.",
    )
    infer_parser.add_argument(
        "--device",
        default="cpu",
        help="Устройство: cpu, cuda, mps или auto.",
    )
    check_lines_parser = subparsers.add_parser(
        "check-ocr-lines",
        help="Проверить папку изображений строк.",
    )
    check_lines_parser.add_argument(
        "--images",
        required=True,
        help="Папка с изображениями строк.",
    )
    check_lines_parser.add_argument(
        "--checkpoint",
        required=True,
        help="Путь к checkpoint.",
    )
    check_lines_parser.add_argument(
        "--ground-truth",
        default=None,
        help="JSONL с правильными строками.",
    )
    check_lines_parser.add_argument(
        "--output",
        required=True,
        help="Куда сохранить отчет JSON.",
    )
    check_lines_parser.add_argument(
        "--device",
        default="cpu",
        help="Устройство: cpu, cuda, mps или auto.",
    )
    return parser


def render_report(config: AppConfig, directory_statuses: dict[str, str]) -> str:
    lines = [
        f"Проект: {config.project_name}",
        f"Режим: {config.run_mode}",
        f"Конфиг: {config.config_path}",
        f"Текущая папка: {Path.cwd()}",
        f"Python: {platform.python_version()}",
        f"Файл manifest: {config.manifest_path}",
        "Папки:",
    ]

    for name, path in config.directories.items():
        status = directory_statuses[name]
        lines.append(f"- {name}: {path} ({status})")

    lines.append("Все ок.")
    return "\n".join(lines)


def render_registration_report(
    registered_documents: list[RegisteredDocument], manifest_path: Path
) -> str:
    lines = [
        f"Файл manifest: {manifest_path}",
        f"Добавил файлов: {len(registered_documents)}",
    ]

    for document in registered_documents:
        lines.append(
            f"- {document.document_id} | {document.document_kind} | {document.original_name}"
        )

    return "\n".join(lines)


def render_pdf_ingestion_report(result: PdfIngestionResult | None) -> str:
    if result is None:
        return "PDF пока не готов."

    lines = [
        f"Документ: {result.document_id}",
        f"Файл: {result.original_name}",
        f"Страниц: {result.page_count}",
        f"Страниц с текстом: {result.text_layer_page_count}",
        f"Сохранил страницы: {result.page_manifest_path}",
    ]
    return "\n".join(lines)


def render_image_ingestion_report(result: ImageIngestionResult | None) -> str:
    if result is None:
        return "Картинка пока не готова."

    page = result.pages[0]
    lines = [
        f"Документ: {result.document_id}",
        f"Файл: {result.original_name}",
        f"Размер: {page.width}x{page.height}",
        f"Режим: {page.image_mode}",
        f"Сохранил manifest: {result.page_manifest_path}",
        f"Сохранил копию: {result.normalized_image_path}",
    ]
    return "\n".join(lines)


def render_preprocess_report(result: ImagePreprocessResult | None) -> str:
    if result is None:
        return "Картинка пока не готова."

    metadata = result.metadata
    steps = ", ".join(metadata.steps) if metadata.steps else "без шагов"
    lines = [
        f"Документ: {result.document_id}",
        f"Файл: {result.original_name}",
        f"Шаги: {steps}",
        f"Размер: {metadata.width}x{metadata.height}",
    ]

    if metadata.deskew_applied:
        lines.append(f"Повернул на: {metadata.deskew_angle} град.")
    else:
        lines.append("Поворот не понадобился.")

    lines.append(f"Сохранил результат: {result.preprocessed_image_path}")
    lines.append(f"Сохранил метаданные: {result.metadata_path}")
    return "\n".join(lines)


def render_line_extraction_report(result: LineExtractionResult | None) -> str:
    if result is None:
        return "Строки пока не выделены."

    lines = [
        "Открыл страницу",
        f"Файл: {result.source_image_path}",
        "Ищу строки",
        f"Нашел {result.line_count} строк",
        f"Сохранил строки сюда: {result.lines_dir}",
        f"Сохранил manifest: {result.manifest_path}",
        f"Сохранил картинку для проверки: {result.preview_path}",
    ]
    return "\n".join(lines)


def render_page_ocr_report(result: PageOcrResult | None) -> str:
    if result is None:
        return "Страница пока не распознана."

    lines = [
        "Загружаю manifest",
        f"Manifest: {result.source_manifest}",
        f"Нашел {result.line_count} строк",
        "Загружаю модель",
        f"Checkpoint: {result.checkpoint_path}",
        "Распознаю строки",
        f"Распознано строк: {result.recognized_line_count}",
    ]

    if result.failed_line_count:
        lines.append(f"Не получилось строк: {result.failed_line_count}")

    lines.append(f"Сохранил результат: {result.json_path}")
    lines.append(f"Сохранил текст: {result.text_path}")
    return "\n".join(lines)


def render_page_image_ocr_report(result: PageImageOcrResult | None) -> str:
    if result is None:
        return "Страница пока не обработана."

    lines = [
        "Открыл страницу",
        f"Файл: {result.source_image_path}",
        "Ищу строки",
        f"Нашел {result.line_count} строк",
        "Загружаю модель",
        f"Checkpoint: {result.checkpoint_path}",
        "Распознаю строки",
        f"Распознано строк: {result.recognized_line_count}",
    ]

    if result.failed_line_count:
        lines.append(f"Не получилось распознать {result.failed_line_count} строки")
        lines.append("Остальные строки сохранены")

    lines.append(f"Сохранил line_manifest: {result.line_manifest_path}")
    lines.append(f"Сохранил preview: {result.preview_path}")
    lines.append(f"Сохранил текст страницы: {result.page_text_json_path}")
    lines.append(f"Сохранил простой текст: {result.page_text_txt_path}")
    lines.append(f"Сохранил run_manifest: {result.run_manifest_path}")
    lines.append("Готово")
    return "\n".join(lines)


def render_dataset_report(result: OcrDatasetResult | None) -> str:
    if result is None:
        return "Датасет пока не готов."

    lines = [
        f"Папка: {result.output_dir}",
        f"Всего примеров: {result.total_samples}",
        f"Train: {result.train_samples}",
        f"Val: {result.val_samples}",
        f"Аннотации train: {result.train_annotations_path}",
        f"Аннотации val: {result.val_annotations_path}",
        f"Метаданные: {result.metadata_path}",
        f"Режим генерации: {result.generation_mode}",
    ]

    if result.fonts_used:
        lines.append(f"Шрифты: {', '.join(result.fonts_used)}")
    return "\n".join(lines)


def render_model_check_report(result: OcrModelCheckResult | None) -> str:
    if result is None:
        return "Модель пока не проверена."

    return "\n".join(
        [
            "Модель создалась.",
            f"Папка с датасетом: {result.dataset_path}",
            f"Беру split: {result.split}",
            f"Входной батч: {result.batch_shape}",
            f"Выход модели: {result.logits_shape}",
            f"Длины выхода: {result.output_lengths}",
            f"Число классов: {result.num_classes}",
            "Прогон батча прошел нормально.",
            "Проверка прошла.",
        ]
    )


def render_training_report(result: OcrTrainingResult | None) -> str:
    if result is None:
        return "Обучение пока не запустилось."

    lines = [
        "Начинаю обучение.",
        f"Папка с датасетом: {result.dataset_path}",
        f"Папка с результатом: {result.output_dir}",
        f"Устройство: {result.device}",
    ]

    for epoch in result.history:
        line = (
            f"Эпоха {epoch.epoch} из {result.epochs_ran}"
            f" | Train loss: {epoch.train_loss:.4f}"
            f" | Val loss: {epoch.val_loss:.4f}"
            f" | Ошибка по символам: {epoch.val_cer:.4f}"
            f" | Точное совпадение: {epoch.exact_match:.1%}"
        )
        if epoch.was_best:
            line += " | сохранил лучший чекпоинт"
        lines.append(line)

    last_epoch = result.history[-1]
    lines.append(f"Лучший val loss: {result.best_val_loss:.4f}")
    lines.append(f"Сохранил лучший чекпоинт: {result.best_checkpoint_path}")
    lines.append(f"Сохранил матрицу ошибок: {last_epoch.error_matrix_path}")
    lines.append(f"Сохранил примеры: {last_epoch.examples_path}")
    lines.append(f"Сохранил историю: {result.history_path}")
    lines.append("Обучение завершено.")
    return "\n".join(lines)


def render_inference_report(result: OcrInferenceResult | None) -> str:
    if result is None:
        return "Распознавание пока не запустилось."

    lines = [
        "Загрузил модель.",
        f"Checkpoint: {result.checkpoint_path}",
        f"Открыл изображение: {result.image_path}",
        f"Устройство: {result.device}",
        f"Распознанный текст: {result.prediction}",
    ]
    if result.output_path is not None:
        lines.append(f"Результат сохранен: {result.output_path}")
    return "\n".join(lines)


def render_line_check_report(result: LineCheckResult | None) -> str:
    if result is None:
        return "Проверка строк пока не запустилась."

    lines = [
        "Проверяю папку со строками.",
        f"Папка: {result.images_dir}",
        f"Нашел изображений: {result.image_count}",
    ]

    if result.has_ground_truth:
        lines.append("Разметка найдена, считаю ошибки.")
        lines.append(f"Средняя ошибка по символам: {result.average_cer:.4f}")
        lines.append(f"Точных строк: {result.exact_match_rate:.1%}")
    else:
        lines.append("Разметки нет, сохраняю только предсказания.")

    lines.append(f"Отчет сохранен: {result.report_path}")
    return "\n".join(lines)
