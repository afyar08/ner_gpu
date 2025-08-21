import json
import os
from glob import glob


def main() -> None:
    # Path ke folder annotations
    annotations_folder = os.path.join(os.path.dirname(__file__), "annotations")

    # Cari semua file annotations_*.json
    annotation_files = glob(os.path.join(annotations_folder, "annotations_*.json"))

    # Struktur data gabungan
    merged_data = {"classes": [], "annotations": []}

    # Set untuk menyimpan classes unik
    unique_classes = set()

    # Loop untuk setiap file annotation
    for file_path in sorted(annotation_files):
        print(f"Processing: {os.path.basename(file_path)}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

            # Tambahkan classes ke set (untuk menghindari duplikasi)
            unique_classes.update(data.get("classes", []))

            # Tambahkan semua annotations
            merged_data["annotations"].extend(data.get("annotations", []))

    # Convert set ke list dan sort
    merged_data["classes"] = sorted(list(unique_classes))

    # Simpan ke file baru
    output_file = os.path.join(annotations_folder, "annotations.json")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)

    print(f"\nMerged annotations saved to: {output_file}")
    print(f"Total classes: {len(merged_data['classes'])}")
    print(f"Total annotations: {len(merged_data['annotations'])}")
    print(f"Classes: {merged_data['classes']}")


if __name__ == "__main__":
    main()
