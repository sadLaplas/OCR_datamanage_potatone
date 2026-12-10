import json
import math

import pytest

from docmanage.cli import main
from docmanage.collection_search import build_collection_index, search_collection
from docmanage.document_collection import load_document_manifest
from docmanage.search import search_page_chunks
from docmanage.tfidf_search import SearchError
from tests.test_document_collection import create_collection, create_document


@pytest.fixture
def collection(tmp_path):
    a = create_document(tmp_path / "a", "a:b", [("c", 1, ["python python данные"]), ("p2", 3, ["python обучение"])], 5)
    b = create_document(tmp_path / "b", "a", [("b:c", 1, ["таблица данные"]), ("p2", None, ["нейронная сеть"])])
    return create_collection(tmp_path, a, b), a, b


def test_tfidf_and_bm25_recalculate_global_statistics(collection):
    path, _, _ = collection
    full = build_collection_index(path)
    scoped = build_collection_index(path, document_ids=["a:b"])
    assert full.model.indexed_chunk_count == 4 and scoped.model.indexed_chunk_count == 2
    assert full.model.idf["python"] == pytest.approx(math.log(5 / 3) + 1)
    assert full.model.idf["данные"] == pytest.approx(math.log(5 / 3) + 1)
    assert full.model.idf["обучение"] == pytest.approx(math.log(5 / 2) + 1)
    assert scoped.model.idf["python"] == 1
    bm = build_collection_index(path, algorithm="bm25")
    bm_scoped = build_collection_index(path, document_ids=["a:b"], algorithm="bm25")
    assert bm.model.average_length == 2.25 and bm_scoped.model.average_length == 2.5
    assert bm.model.idf["python"] == pytest.approx(math.log(2))
    assert bm_scoped.model.idf["python"] == pytest.approx(math.log(1.2))
    assert bm.search("python")["results"][0]["score"] != bm_scoped.search("python")["results"][0]["score"]
    assert full.search("python") == full.search("python")
    assert not full.search("мореплавание")["results"]


def test_scope_and_composite_ids_survive_collision(collection):
    path, a, _ = collection
    all_results = build_collection_index(path).search("данные", 5)
    assert {tuple(row["chunk_key"]) for row in all_results["results"]} == {
        ("a:b", "c", "chunk_0001"), ("a", "b:c", "chunk_0001"),
    }
    one = search_collection(path, "python", page_keys=[("a:b", "c")])
    assert one["selected_pages"] == [{"document_id": "a:b", "page_id": "c"}]
    assert one["index_scope"] == "selected_before_indexing"
    old = search_page_chunks(load_document_manifest(a).pages[0].chunks_path, "python")
    for key in ("chunk_id", "block_id", "text", "line_ids", "start_char", "end_char", "score"):
        assert one["results"][0][key] == old["results"][0][key]


@pytest.mark.parametrize("options", [
    {"document_ids": ["unknown"]}, {"document_ids": ["a", "a"]},
    {"document_ids": [False]}, {"page_keys": ["p2"]},
    {"page_keys": [("a:b", "unknown")]}, {"page_keys": [("a", "p2"), ("a", "p2")]},
    {"document_ids": ["a"], "page_keys": [("a:b", "p2")]},
])
def test_bad_filters_are_not_silently_ignored(collection, options):
    with pytest.raises(SearchError):
        build_collection_index(collection[0], **options)


def test_only_selected_pages_are_read(collection):
    path, _, b = collection
    page = load_document_manifest(b).pages[1]
    page.chunks_path.write_text("повреждено", encoding="utf-8")
    assert search_collection(path, "python", document_ids=["a:b"])["selected_page_count"] == 2
    assert search_collection(path, "данные", page_keys=[("a", "b:c")])["result_count"] == 1
    with pytest.raises(SearchError, match="Документ a, страница p2 .*Изменился файл"):
        search_collection(path, "данные")


def test_equal_scores_keep_manifest_order_and_empty_pages_stay_visible(tmp_path):
    a = create_document(tmp_path / "a", "z", [("p", 7, ["Данные."]), ("blank", 8, ["!?"])], 8)
    b = create_document(tmp_path / "b", "a", [("p", None, ["Данные."])])
    path = create_collection(tmp_path, a, b)
    report = search_collection(path, "данные", document_ids=["a", "z"])
    assert [row["document_id"] for row in report["results"]] == ["z", "a"]
    assert report["selected_page_count"] == 3 and report["excluded_chunk_count"] == 1
    assert report["indexed_chunk_count"] == 2 and report["warnings"]
    assert report["results"][-1]["page_number"] is None


def test_cli_supports_collection_and_protects_manifests(collection, tmp_path, capsys):
    path, a, _ = collection
    output = tmp_path / "отчёт.json"
    base = ["search", "--collection", str(path), "--query", "python", "--algorithm", "bm25",
            "--document", "a:b", "--page", "a:b", "c", "--top-k", "1", "--output"]
    assert main([*base, str(output)]) == 0
    assert "Подготовленных страниц: 1" in capsys.readouterr().out
    report = json.loads(output.read_bytes())
    assert report["result_count"] == 1 and report["results"][0]["source_chunks"].endswith("page_chunks.json")
    original = path.read_bytes()
    assert main([*base, str(path)]) == 1
    assert path.read_bytes() == original
    with pytest.raises(SystemExit) as exc:
        main(["search", "--collection", str(path), "--chunks", str(a), "--query", "python"])
    assert exc.value.code == 2
