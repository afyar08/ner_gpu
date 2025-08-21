import json
import os

import spacy
from spacy.tokens import DocBin
from tqdm import tqdm


def main() -> None:
    nlp = spacy.blank("en")  # load sebuah spacy model baru
    db = DocBin()  # membuat DocBin object

    json_file_path: str = os.path.join(
        os.path.dirname(__file__), "annotations", "annotations.json"
    )
    with open(json_file_path, "r", encoding="utf-8") as file:
        train_data = json.load(file)  # load data json

    total_entities = 0
    skipped_entities = 0
    failed_entities = []  # Simpan yang gagal untuk debug
    success_entities = []  # Simpan yang berhasil untuk debug

    for i, (text, annot) in enumerate(tqdm(train_data["annotations"])):
        # Skip jika tidak ada entities
        if not annot.get("entities"):
            continue

        # Tidak perlu normalisasi lagi karena text sudah bersih dari awal
        doc = nlp.make_doc(text)
        ents = []

        for start, end, label in annot["entities"]:
            total_entities += 1
            span = doc.char_span(start, end, label=label, alignment_mode="contract")

            if span is None:
                skipped_entities += 1
                # Debug tokenisasi untuk entity yang gagal
                entity_text = text[start:end]

                # Cek tokenisasi di sekitar area yang gagal
                debug_start = max(0, start - 10)
                debug_end = min(len(text), end + 10)
                debug_text = text[debug_start:debug_end]
                debug_doc = nlp(debug_text)

                print(f"\n🔍 Debug failed entity: '{entity_text}'")
                print(f"Text around entity: '{debug_text}'")
                print("Tokens in this area:")
                for token in debug_doc:
                    token_start = debug_start + token.idx
                    token_end = token_start + len(token.text)
                    print(f"  Token: '{token.text}' ({token_start}-{token_end})")

                # Simpan info entity yang gagal
                context = (
                    text[max(0, start - 20) : start]
                    + "["
                    + entity_text
                    + "]"
                    + text[end : end + 20]
                )
                failed_entities.append(
                    {
                        "doc_index": i,
                        "entity_text": entity_text,
                        "position": f"{start}-{end}",
                        "label": label,
                        "context": context,
                    }
                )
            else:
                # Simpan info entity yang berhasil
                entity_text = text[start:end]
                context = (
                    text[max(0, start - 20) : start]
                    + "["
                    + entity_text
                    + "]"
                    + text[end : end + 20]
                )
                success_entities.append(
                    {
                        "doc_index": i,
                        "entity_text": entity_text,
                        "position": f"{start}-{end}",
                        "label": label,
                        "context": context,
                    }
                )
                ents.append(span)

        doc.ents = ents
        db.add(doc)

    spacy_file_path: str = os.path.join(
        os.path.dirname(__file__), "training_data.spacy"
    )
    db.to_disk(spacy_file_path)

    print(f"\nSummary:")
    print(f"Total entities: {total_entities}")
    print(f"Skipped entities: {skipped_entities}")
    if total_entities > 0:
        print(
            f"Success rate: {((total_entities - skipped_entities) / total_entities * 100):.1f}%"
        )

    # Debug entities yang berhasil
    if success_entities:
        print(f"\n✅ Successfully captured entities:")
        for entity in success_entities[
            :20
        ]:  # Batasi hanya 20 pertama agar tidak terlalu panjang
            print(
                f"Doc {entity['doc_index']}: '{entity['entity_text']}' ({entity['position']}) [{entity['label']}]"
            )
            print(f"Context: {entity['context']}")
            print("---")

        if len(success_entities) > 20:
            print(f"... and {len(success_entities) - 20} more successful entities")

    # Debug entities yang gagal
    if failed_entities:
        print(f"\n❌ Failed entities details:")
        for entity in failed_entities:
            print(
                f"Doc {entity['doc_index']}: '{entity['entity_text']}' ({entity['position']}) [{entity['label']}]"
            )
            print(f"Context: {entity['context']}")
            print("---")


if __name__ == "__main__":
    main()
