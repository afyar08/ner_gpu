import json
import os
import re

from bs4 import BeautifulSoup


def clean_html_glints(text: str) -> str:
    return BeautifulSoup(text, "html.parser").get_text(separator=" ")


def clean_html_kalibrr(text: str) -> str:
    # Langkah 1: Hilangkan karakter escape seperti \n, \t, dll
    cleaned_text = text.replace("\\n", " ").replace("\\t", " ")

    # Langkah 2: Parse HTML dengan BeautifulSoup
    soup = BeautifulSoup(cleaned_text, "html.parser")

    # Langkah 3: Extract text dengan separator spasi
    text_only = soup.get_text(separator=" ")

    # Langkah 4: Hilangkan spasi berlebih dan bersihkan
    cleaned_text = re.sub(r"\s+", " ", text_only)

    return cleaned_text.strip()


def determine_source(job_url: str) -> str:
    """
    Tentukan sumber berdasarkan job_url
    """
    if "glints" in job_url:
        return "glints"
    elif "kalibrr" in job_url:
        return "kalibrr"
    else:
        return "unknown"


def remove_emojis_and_special_chars(text: str) -> str:
    """
    Menghilangkan emoji dan karakter spesial dari text
    Hanya mempertahankan ASCII printable characters, whitespace, dan beberapa karakter khusus penting
    """
    result = ""
    for char in text:
        # Pertahankan karakter ASCII printable dan whitespace
        if char.isascii() and (char.isprintable() or char.isspace()):
            result += char
        # Pertahankan karakter dash/strip penting (em dash, en dash, hyphen)
        elif char in ["–", "—", "-", "•", "·", "‚", '"', '"', """, """]:
            result += char
        # Ganti emoji dan karakter spesial lainnya dengan spasi
        else:
            result += " "

    return result


def fix_punctuation_spacing(text: str) -> str:
    """
    Menambahkan spasi sebelum titik dan koma pada kata yang diikuti oleh spasi atau akhir string.
    Juga memisahkan kata yang digabung dengan slash kecuali singkatan tertentu.
    Contoh:
    - "UI/UX." menjadi "UI/UX ."
    - "Python, Golang" menjadi "Python , Golang"
    - "SQL/NoSQL" menjadi "SQL / NoSQL"
    Tidak mengubah: "react.js", "vue.js", ".net", "CI/CD", "UI/UX", dll.
    """
    # Daftar singkatan yang boleh digabung dengan slash
    allowed_slash_combinations = {"CI/CD", "UI/UX", "TCP/UDP"}

    # Pattern untuk titik: kata yang diikuti titik dan kemudian spasi atau akhir string
    dot_pattern = r"(?<!\.)(\w+)\.(?=\s|$)"

    # Pattern untuk koma: kata yang diikuti koma dan kemudian spasi atau akhir string
    comma_pattern = r"(\w+),(?=\s|$)"

    # Pattern untuk slash: kata/kata yang bukan singkatan yang diizinkan
    slash_pattern = r"\b(\w+)/(\w+)\b"

    def replace_slash(match):
        full_match = match.group(0)
        word1 = match.group(1)
        word2 = match.group(2)

        # Jika kombinasi ada dalam daftar yang diizinkan, biarkan apa adanya
        if full_match.upper() in [
            combo.upper() for combo in allowed_slash_combinations
        ]:
            return full_match

        # Jika keduanya singkatan pendek (<=3 karakter), biarkan apa adanya
        if len(word1) <= 3 and len(word2) <= 3:
            return full_match

        # Selain itu, pisahkan dengan spasi
        return f"{word1} / {word2}"

    # Ganti titik dengan kata + spasi + titik
    result = re.sub(dot_pattern, r"\1 .", text)

    # Ganti koma dengan kata + spasi + koma
    result = re.sub(comma_pattern, r"\1 ,", result)

    # Ganti slash yang perlu dipisah
    result = re.sub(slash_pattern, replace_slash, result)

    return result


def main() -> None:
    json_file_path: str = os.path.join(
        os.path.dirname(__file__), "data", "scraped_job_data.json"
    )

    with open(json_file_path, "r", encoding="utf-8") as f:
        jobs: list[dict[str, any]] = json.load(f)["data"]

    batch_size: int = 50

    # Group jobs by source
    job_descriptions_with_source = []
    for job in jobs:
        job_url = job.get("job_url", "")
        source = determine_source(job_url)
        description = job.get("job_description", "")
        job_descriptions_with_source.append((description, source))

    for i in range(0, len(job_descriptions_with_source), batch_size):
        batch = job_descriptions_with_source[i : i + batch_size]
        file_index: int = (i // batch_size) + 1
        filename: str = os.path.join(
            os.path.dirname(__file__), "descriptions", f"descriptions{file_index}.txt"
        )

        with open(filename, "w", encoding="utf-8") as f:
            for idx, (desc, source) in enumerate(batch):
                # Pilih metode cleaning berdasarkan source
                if source == "glints":
                    cleaned_desc = clean_html_glints(desc).strip()
                elif source == "kalibrr":
                    cleaned_desc = clean_html_kalibrr(desc).strip()
                else:
                    # Default ke cara lama jika source tidak dikenal
                    cleaned_desc = clean_html_glints(desc).strip()

                # Langkah preprocessing lanjutan:
                cleaned_desc = remove_emojis_and_special_chars(
                    cleaned_desc
                )  # Hilangkan emoji
                cleaned_desc = fix_punctuation_spacing(cleaned_desc)  # Fix spacing

                if idx == len(batch) - 1:
                    f.write(cleaned_desc)
                else:
                    f.write(cleaned_desc + "\n")


if __name__ == "__main__":
    main()