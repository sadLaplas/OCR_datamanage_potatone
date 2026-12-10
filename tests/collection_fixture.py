import argparse
import json
from pathlib import Path

from docmanage.collection_search import build_collection_index
from docmanage.page_structure import save_page_json
from tests.test_document_collection import create_collection, create_document


FIXTURE = Path(__file__).with_name("collection_fixtures") / "corpus.json"


def build_fixture(root: Path) -> tuple[Path, Path]:
    data = json.loads(FIXTURE.read_bytes())
    manifests = [create_document(root / doc, doc, pages, total, name=name)
                 for doc, name, total, pages in data["documents"]]
    collection = create_collection(root, *manifests)
    index = build_collection_index(collection)
    page_ids = {doc: [page[0] for page in pages] for doc, _, _, pages in data["documents"]}
    annotations = []
    for i, (split, category, query, question, refs, scope) in enumerate(data["examples"], 1):
        gold, relevant = [], []
        docs = scope.get("selected_document_ids", [])
        pages = list(map(tuple, scope.get("selected_pages", [])))

        def in_scope(key):
            return (not docs or key[0] in docs) and (not pages or key in pages)

        for doc, position, block_index, *excerpt in refs:
            page_id = page_ids[doc][position]
            source = index.pages[(doc, page_id)].source
            block_id, block = list(source.blocks.items())[block_index]
            text = excerpt[0] if excerpt else block["text"]
            start = block["text"].index(text)
            end = start + len(text)
            gold.append({"document_id": doc, "page_id": page_id, "block_id": block_id, "text": text,
                         "start_char": start, "end_char": end})
            if in_scope((doc, page_id)):
                for chunk in source.corpus.chunks:
                    if chunk["block_id"] == block_id and chunk["start_char"] < end and start < chunk["end_char"]:
                        key = [doc, page_id, chunk["chunk_id"]]
                        if key not in relevant:
                            relevant.append(key)
        annotations.append({
            "question_id": f"question_{i:03d}", "query_id": f"query_{i:03d}", "category": category,
            "split": split, "query": query, "question": question, **scope,
            "relevant_chunks": relevant, "gold_answers": gold,
            "answerable_in_collection": bool(gold),
            "answerable_in_scope": any(in_scope((span["document_id"], span["page_id"])) for span in gold),
        })
    path = root / "annotations.json"
    save_page_json({"origin": data["origin"], "examples": annotations}, path)
    return collection, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Собрать учебную коллекцию для этапа 22.")
    parser.add_argument("--output", type=Path, required=True, help="Папка для новой коллекции.")
    args = parser.parse_args()
    collection_path, annotations_path = build_fixture(args.output)
    print(f"Готовые файлы: {collection_path} и {annotations_path}")
