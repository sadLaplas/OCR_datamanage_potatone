import json
import shutil

import pytest

from docmanage.cli import main
from docmanage.document_collection import (
    load_collection_manifest, load_document_manifest, load_prepared_page, prepare_collection, prepare_document,
)
from docmanage.documents import build_document_record, save_manifest
from docmanage.page_structure import save_page_json
from docmanage.text_chunking import chunk_page_structure
from docmanage.tfidf_search import SearchError


def create_document(root, document_id, pages, total=None, name=None):
    entries = []
    for i, (page_id, number, texts) in enumerate(pages):
        directory = root / f"страница {i}"
        blocks = []
        for j, text in enumerate(texts, 1):
            line_id = f"line_{j:04d}"
            bbox = [0, j * 20, 100, j * 20 + 10]
            blocks.append({"block_id": f"block_{j:04d}", "text": text, "bbox": bbox, "line_ids": [line_id],
                           "lines": [{"line_id": line_id, "text": text, "bbox": bbox}]})
        page = {"schema_version": 1, "document_id": document_id, "page_id": page_id, "blocks": blocks,
                "block_count": len(blocks), "line_count": len(blocks)}
        chunks = chunk_page_structure(page, 100)
        structure, fragments = directory / "page_structure.json", directory / "page_chunks.json"
        save_page_json(page, structure)
        save_page_json({"source_structure": structure.name, "chunks": chunks}, fragments)
        entries.append({"page_id": page_id, "page_number": number, "structure_path": str(structure.relative_to(root)),
                        "chunks_path": str(fragments.relative_to(root))})
    spec = root / "spec.json"
    save_page_json({"document_id": document_id, "document_name": name or f"Учебный {document_id}", "source_type": "authored",
                    "total_page_count": total, "pages": entries}, spec)
    manifest = root / "document_manifest.json"
    prepare_document(spec, manifest)
    return manifest


def create_collection(root, *manifests):
    path = root / "collection_manifest.json"
    prepare_collection(list(manifests), path, collection_id="учебная", collection_name="Учебные материалы")
    return path


def test_collection_is_portable_and_does_not_merge_local_ids(tmp_path, monkeypatch):
    root = tmp_path / "исходная папка"
    a = create_document(root / "А", "док:1", [("p", 3, ["Объём данных."]), ("next", 1, ["Первая."])], 7)
    b = create_document(root / "Б", "док:2", [("p", None, ["Другой текст."]), ("other", 2, [])])
    path = create_collection(root, a, b)
    snapshots = {file.relative_to(root): file.read_bytes() for file in root.rglob("*.json")}
    moved = tmp_path / "новая папка"
    shutil.move(root, moved)
    monkeypatch.chdir(tmp_path)
    collection = load_collection_manifest(moved / path.name)
    doc_a, doc_b = [load_document_manifest(path) for path in collection.manifests.values()]
    assert [page.page_number for page in doc_a.pages] == [3, 1]
    assert doc_a.unprepared_page_count == 5 and doc_b.pages[0].page_number is None
    sources = [load_prepared_page(doc, doc.pages[0]) for doc in (doc_a, doc_b)]
    assert [source.corpus.chunks[0]["chunk_id"] for source in sources] == ["chunk_0001"] * 2
    assert [source.blocks["block_0001"]["text"] for source in sources] == ["Объём данных.", "Другой текст."]
    assert load_prepared_page(doc_b, doc_b.pages[1]).corpus.chunks == ()
    assert all((moved / file).read_bytes() == raw for file, raw in snapshots.items())


def test_hash_and_identity_mismatch_fail_with_page_context(tmp_path):
    path = create_document(tmp_path, "A", [("p", 1, ["Данные."])])
    doc = load_document_manifest(path)
    page = doc.pages[0]
    source = json.loads(page.structure_path.read_bytes())
    source["document_id"] = "B"
    page.structure_path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(SearchError, match="Документ A, страница p .*Изменился файл"):
        load_prepared_page(doc, page)
    with pytest.raises(SearchError, match="document_id"):
        prepare_document(tmp_path / "spec.json", tmp_path / "another.json")


def test_prepared_page_number_is_reused_and_cannot_be_replaced(tmp_path):
    path = create_document(tmp_path, "A", [("p", None, ["Данные."])], 8)
    page = load_document_manifest(path).pages[0]
    original = json.loads(page.structure_path.read_bytes())
    page.structure_path.write_text(json.dumps({**original, "page_number": 7}), encoding="utf-8")
    spec = tmp_path / "spec.json"
    fixed = tmp_path / "fixed_manifest.json"
    assert prepare_document(spec, fixed)["pages"][0]["page_index"] == 6
    assert load_document_manifest(fixed).pages[0].page_number == 7
    record = json.loads(spec.read_bytes())
    record["pages"][0]["page_number"] = 3
    spec.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SearchError, match="Номер страницы не совпал"):
        prepare_document(spec, tmp_path / "wrong_manifest.json")


@pytest.mark.parametrize("damage", ["schema", "bbox"])
def test_page_schema_and_block_geometry_are_checked(tmp_path, damage):
    path = create_document(tmp_path, "A", [("p", 1, ["Данные."])])
    page = load_document_manifest(path).pages[0]
    original = json.loads(page.structure_path.read_bytes())
    if damage == "schema":
        original["schema_version"] = 2
    else:
        original["blocks"][0]["bbox"] = [5, 20, 100, 30]
    page.structure_path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(SearchError):
        prepare_document(tmp_path / "spec.json", tmp_path / "wrong_manifest.json")


def test_empty_collection_and_document(tmp_path):
    path = create_document(tmp_path / "empty", "E", [], 10)
    doc = load_document_manifest(path)
    assert not doc.pages and doc.unprepared_page_count == 10
    assert load_collection_manifest(create_collection(tmp_path)).manifests == {}


@pytest.mark.parametrize("changes", [
    {"prepared_page_count": 0}, {"schema_version": True}, {"pages": [None]}, {"total_page_count": 0},
    {"unprepared_page_count": 8},
])
def test_broken_document_manifests(tmp_path, changes):
    path = create_document(tmp_path, "A", [("p", 1, [])], 1)
    payload = json.loads(path.read_bytes())
    path.write_text(json.dumps({**payload, **changes}), encoding="utf-8")
    with pytest.raises(SearchError):
        load_document_manifest(path)


def test_duplicate_ids_and_no_overwrite(tmp_path):
    a = create_document(tmp_path / "a", "same", [("p", 1, [])])
    b = create_document(tmp_path / "b", "same", [("p", 1, [])])
    with pytest.raises(SearchError, match="Дублируется документ"):
        create_collection(tmp_path, a, b)
    path = create_collection(tmp_path, a)
    original = path.read_bytes()
    with pytest.raises(SearchError):
        create_collection(tmp_path, a)
    assert path.read_bytes() == original
    spec = a.with_name("spec.json")
    content = json.loads(spec.read_bytes())
    content["pages"] *= 2
    spec.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(SearchError, match="Дублируется страница"):
        prepare_document(spec, a.with_name("another.json"))


def test_registered_metadata_is_reused_and_missing_original_is_not_required(tmp_path):
    original = tmp_path / "оригинал.pdf"
    original.write_bytes(b"sample")
    registered = build_document_record(original, str(original))
    registry = tmp_path / "registry.json"
    save_manifest(registry, "demo", [registered])
    spec = tmp_path / "spec.json"
    save_page_json({"document_id": registered.document_id, "pages": []}, spec)
    report = prepare_document(spec, tmp_path / "doc.json", registry=registry)
    assert (report["document_name"], report["source_type"], report["source_sha256"]) == (
        original.name, "pdf", registered.sha256,
    )
    original.unlink()
    assert load_document_manifest(tmp_path / "doc.json").source_path == original


def test_cli_builds_manifests_and_handles_missing_files(tmp_path, capsys):
    a = create_document(tmp_path / "a", "A", [("p", 1, ["Данные."])], 3)
    rebuilt = tmp_path / "документ.json"
    assert main(["prepare-document", "--spec", str(a.with_name("spec.json")), "--output", str(rebuilt)]) == 0
    assert "Не подготовлено страниц: 2" in capsys.readouterr().out
    output = tmp_path / "коллекция.json"
    assert main(["prepare-collection", "--document", str(rebuilt), "--output", str(output)]) == 0
    assert list(load_collection_manifest(output).manifests) == ["A"]
    assert main(["prepare-collection", "--document", str(tmp_path), "--output", str(output)]) == 1
    assert "Traceback" not in capsys.readouterr().err
