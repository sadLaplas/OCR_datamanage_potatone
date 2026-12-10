import json
from pathlib import Path

import pytest

from docmanage.cli import main


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def chunks(tmp_path):
    texts = ["Данные Python", "Сеть", "PYTHON python", "!?"]
    records = [
        {"chunk_id": f"c{i}", "block_id": f"b{i}", "start_char": 0, "end_char": len(text),
         "line_ids": [f"l{i}"], "text": text}
        for i, text in enumerate(texts)
    ]
    return write_json(tmp_path / "фрагменты страницы.json", {
        "chunks": records, "source_structure": "отсутствующая структура.json",
    })


def test_search_help(capsys):
    with pytest.raises(SystemExit, match="0"):
        main(["search", "--help"])
    help_text = capsys.readouterr().out
    assert all(arg in help_text for arg in ("--chunks", "--query", "--top-k", "--output"))
    assert all(arg in help_text for arg in ("--algorithm", "--tokenizer", "--k1", "--b"))


def test_search_cli_ranks_saves_and_preserves_input(chunks, tmp_path, capsys):
    output = tmp_path / "новая папка" / "результат.json"
    original = chunks.read_bytes()
    args = ["search", "--chunks", str(chunks),
            "--query", '  "Python"  ', "--top-k", "2", "--output", str(output)]
    assert main(args) == 0
    console = capsys.readouterr().out
    assert "Фрагментов для поиска: 3" in console
    assert "Сходство: 1.0000" in console and str(output) in console
    report = json.loads(output.read_bytes())
    assert report["algorithm"] == "tfidf_cosine" and report["tokenizer"] == "basic"
    assert "parameters" not in report
    assert report["query"] == '  "Python"  '
    assert report["query_tokens"] == ["python"]
    assert report["corpus_chunk_count"] == 4
    assert report["result_count"] == 2
    assert [(item["rank"], item["chunk_id"]) for item in report["results"]] == [(1, "c2"), (2, "c0")]
    assert report["results"][0]["score"] == pytest.approx(1)
    assert report["results"][1]["score"] == pytest.approx(0.6053485081062916)
    assert "Данные Python" in output.read_text(encoding="utf-8")
    assert chunks.read_bytes() == original
    assert main([*args[:3], "--query", "python", "--top-k", "1"]) == 0
    assert "Найдено результатов: 1" in capsys.readouterr().out


def test_unknown_query_saves_empty_report(chunks, tmp_path, capsys):
    output = tmp_path / "empty.json"
    assert main(["search", "--chunks", str(chunks), "--query", "навигатор", "--output", str(output)]) == 0
    assert "Подходящие фрагменты не найдены" in capsys.readouterr().out
    report = json.loads(output.read_bytes())
    assert report["result_count"] == 0 and report["results"] == []


def test_no_indexable_chunks(tmp_path, capsys):
    path = write_json(tmp_path / "chunks.json", {"chunks": []})
    assert main(["search", "--chunks", str(path), "--query", "слово"]) == 0
    assert "нет фрагментов со словами" in capsys.readouterr().out


@pytest.mark.parametrize(("query", "top", "message"), [
    (" ", "5", "Введите поисковый запрос"),
    ("!?", "5", "нет слов или чисел"),
    ("Python", "0", "больше нуля"),
    ("Python", "1.5", "целым и больше нуля"),
])
def test_bad_query_or_limit(chunks, capsys, query, top, message):
    assert main(["search", "--chunks", str(chunks), "--query", query, "--top-k", top]) == 1
    assert message in capsys.readouterr().err


def test_bad_input_files(tmp_path, capsys):
    path = tmp_path / "bad.json"
    for message in ("Нужен файл", "Не удалось прочитать JSON"):
        assert main(["search", "--chunks", str(path), "--query", "query"]) == 1
        assert message in capsys.readouterr().err
        path.write_bytes(b"{")


def test_search_does_not_overwrite_input_or_symlink(chunks, tmp_path, monkeypatch, capsys):
    relative = chunks.relative_to(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = PROJECT_ROOT / "configs" / "base.yaml"
    alias = tmp_path / "alias.json"
    alias.symlink_to(relative)
    original = chunks.read_bytes()
    for output in (relative, alias):
        assert main(["--config", str(config), "search", "--chunks", str(relative),
                     "--query", "Python", "--output", str(output)]) == 1
        assert "Файл уже существует" in capsys.readouterr().err
        assert chunks.read_bytes() == original


def test_report_cannot_take_place_of_missing_source(chunks, capsys):
    output = chunks.parent / "отсутствующая структура.json"
    assert main(["search", "--chunks", str(chunks), "--query", "Python", "--output", str(output)]) == 1
    assert "на месте структуры страницы" in capsys.readouterr().err
    assert not output.exists()


def test_unwritable_output_is_reported(chunks, tmp_path, monkeypatch, capsys):
    output = tmp_path / "blocked.json"
    original_open = Path.open

    def blocked_open(self, *args, **kwargs):
        if self == output:
            raise PermissionError
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", blocked_open)
    assert main(["search", "--chunks", str(chunks), "--query", "Python", "--output", str(output)]) == 1
    assert "Не удалось сохранить результаты" in capsys.readouterr().err
    assert not output.exists()


@pytest.fixture
def prepared_page(tmp_path):
    lines = [
        {"line_id": "l1", "bbox": [0, 10, 150, 20], "text": "Объём Python"},
        {"line_id": "l2", "bbox": [5, 24, 145, 34], "text": "Проверка OCR"},
    ]
    text = write_json(tmp_path / "page_text.json", {
        "page_id": "p1", "source_image": "page.png", "lines": lines, "plain_text": "Объём Python\nПроверка OCR",
    })
    assert main(["group-blocks", str(text)]) == 0
    blocks = tmp_path / "page_blocks.json"
    assert main(["prepare-page-text", "--page-text", str(text), "--page-blocks", str(blocks),
                 "--max-chars", "13"]) == 0
    return text, blocks, tmp_path / "page_structure.json", tmp_path / "page_chunks.json"


def test_full_page_chain_keeps_text_ranges_and_line_geometry(prepared_page, tmp_path):
    text, blocks, structure, chunks = prepared_page
    original = {path: path.read_bytes() for path in prepared_page}
    output = tmp_path / "report.json"
    args = ["search", "--chunks", str(chunks), "--query", "объем", "--output"]
    assert main([*args, str(output)]) == 0
    result, = json.loads(output.read_bytes())["results"]
    block, = json.loads(original[structure])["blocks"]
    assert block["lines"] == json.loads(original[text])["lines"]
    assert result["text"] == block["text"][result["start_char"]:result["end_char"]] == "Объём Python\n"
    source_chunk = json.loads(original[chunks])["chunks"][0]
    assert {key: result[key] for key in source_chunk} == source_chunk
    assert result["page_id"] == "p1"
    for path in prepared_page:
        assert main([*args, str(path.parent / "." / path.name)]) == 1
    assert all(path.read_bytes() == value for path, value in original.items())


@pytest.mark.parametrize(("field", "value", "message"), [
    ("text", "..." + " " * 10, "с текстом блока"),
    ("block_id", "wrong", "с текстом блока"),
    ("line_ids", ["l2"], "со строками блока"),
    ("page_id", "wrong", "page_id"),
])
def test_source_contradictions_are_rejected(prepared_page, field, value, message, capsys):
    *_, chunks = prepared_page
    payload = json.loads(chunks.read_bytes())
    payload["chunks"][0][field] = value
    write_json(chunks, payload)
    assert main(["search", "--chunks", str(chunks), "--query", "OCR"]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("key", ["document_id", "page_id"])
def test_search_rejects_mixed_identity_in_self_contained_chunks(chunks, capsys, key):
    payload = json.loads(chunks.read_bytes())
    payload[key] = "one"
    payload["chunks"][0][key] = "two"
    write_json(chunks, payload)
    assert main(["search", "--chunks", str(chunks), "--query", "Python"]) == 1
    assert key in capsys.readouterr().err


def test_search_detects_different_source_images_but_accepts_equivalent_paths(chunks, capsys):
    payload = json.loads(chunks.read_bytes())
    payload["source_image"] = "page.png"
    payload["chunks"][0]["source_image"] = "./page.png"
    write_json(chunks, payload)
    args = ["search", "--chunks", str(chunks), "--query", "Python"]
    assert main(args) == 0
    payload["chunks"][0]["source_image"] = "other.png"
    write_json(chunks, payload)
    assert main(args) == 1
    assert "source_image" in capsys.readouterr().err


@pytest.mark.parametrize(("damage", "message"), [
    ({"page_number": 2}, "Номера страниц"), ({"schema_version": 2}, "Версия структуры"),
])
def test_search_checks_page_number_and_schema(prepared_page, capsys, damage, message):
    _, _, structure, chunks = prepared_page
    payload = json.loads(chunks.read_bytes())
    write_json(chunks, {**payload, "page_number": 1})
    write_json(structure, {**json.loads(structure.read_bytes()), **damage})
    assert main(["search", "--chunks", str(chunks), "--query", "OCR"]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("query", ["объёмы", "обьем", "размер"])
def test_search_does_not_expand_terms(prepared_page, query, capsys):
    *_, chunks = prepared_page
    assert main(["search", "--chunks", str(chunks), "--query", query]) == 0
    assert "Подходящие фрагменты не найдены" in capsys.readouterr().out


@pytest.mark.parametrize("algorithm", ["tfidf", "bm25"])
@pytest.mark.parametrize("tokenizer", ["basic", "stem"])
def test_search_modes_keep_sources_and_tokenize_the_query(prepared_page, tmp_path, capsys, algorithm, tokenizer):
    *_, chunks = prepared_page
    output = tmp_path / "modes.json"
    args = ["search", "--chunks", str(chunks), "--query", "проверкой OCR", "--algorithm", algorithm,
            "--tokenizer", tokenizer, "--output", str(output)]
    assert main(args) == 0
    report = json.loads(output.read_bytes())
    assert report["algorithm"] == ("bm25" if algorithm == "bm25" else "tfidf_cosine")
    assert report["tokenizer"] == tokenizer
    assert report["query_tokens"] == ["проверк" if tokenizer == "stem" else "проверкой", "ocr"]
    result, = report["results"]
    assert result["rank"] == 1
    record = json.loads(chunks.read_bytes())["chunks"][1]
    assert {key: result[key] for key in record} == record
    console = capsys.readouterr().out
    if algorithm == "bm25":
        assert report["parameters"] == {"k1": 1.5, "b": 0.75}
        assert "Оценка BM25" in console
    else:
        assert "parameters" not in report
        assert "Сходство" in console


@pytest.mark.parametrize("option,value", [("--k1", "0"), ("--b", "0")])
def test_bm25_parameters_are_used(chunks, tmp_path, option, value):
    base = ["search", "--chunks", str(chunks), "--query", "python", "--algorithm", "bm25", "--output"]
    first, second = tmp_path / "default.json", tmp_path / "changed.json"
    assert main([*base, str(first)]) == 0
    assert main([*base, str(second), option, value]) == 0
    default, changed = [json.loads(path.read_bytes()) for path in (first, second)]
    assert changed["parameters"][option[2:]] == float(value)
    assert changed["results"] != default["results"]


@pytest.mark.parametrize("options,message", [
    (["--algorithm", "other"], "Неизвестный алгоритм"),
    (["--tokenizer", "other"], "basic или stem"),
    (["--k1", "1.5"], "только для BM25"),
    (["--algorithm", "tfidf", "--b", "0.75"], "только для BM25"),
    (["--algorithm", "bm25", "--b", "1.1"], "от 0 до 1"),
    (["--algorithm", "bm25", "--k1", "NaN"], "конечным числом"),
    (["--algorithm", "bm25", "--k1", "abc"], "должен быть числом"),
])
def test_search_rejects_wrong_mode_or_parameters(chunks, capsys, options, message):
    assert main(["search", "--chunks", str(chunks), "--query", "python", *options]) == 1
    assert message in capsys.readouterr().err


def test_bm25_without_matches(chunks, tmp_path):
    output = tmp_path / "report.json"
    assert main(["search", "--chunks", str(chunks), "--query", "мореплаватель",
                 "--algorithm", "bm25", "--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["results"] == []
