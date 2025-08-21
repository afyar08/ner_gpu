import json
import os
import re

import spacy
from bs4 import BeautifulSoup


def load_ner_model():
    """Load spaCy NER model dari training result"""
    try:
        # Path ke model-best hasil training
        model_path = os.path.join(
            os.path.dirname(__file__), "training_result", "model-best"
        )

        if not os.path.exists(model_path):
            print(f"Model tidak ditemukan di: {model_path}")
            return None

        print(f"Loading NER model dari: {model_path}")
        ner_model = spacy.load(model_path)
        print("✅ Model berhasil dimuat!")
        return ner_model

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


def remove_html_tags(html_string):
    """Pakai fungsi ini sebelum NER untuk membersihkan HTML tags"""
    if not html_string:
        return ""
    soup = BeautifulSoup(html_string, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def extract_entities_from_text(text: str, ner_model) -> dict[str, set[str]]:
    """Extract semua entities dari text menggunakan NER model"""
    if not text or not ner_model:
        return {
            "hardskills": set(),
            "experience": set(),
        }

    try:
        # Clean text dari HTML tags
        clean_text = remove_html_tags(text)

        # Process text dengan NER model
        doc = ner_model(clean_text)

        # Categorize entities berdasarkan label
        entities = {
            "hardskills": set(),
            "experience": set(),
        }

        for ent in doc.ents:
            entity_text = ent.text.strip()

            if ent.label_ == "HARDSKILL":
                entities["hardskills"].add(entity_text)
            elif ent.label_ == "EXPERIENCE":
                entities["experience"].add(entity_text)

        return entities
    except Exception as e:
        print(f"Error extracting entities: {e}")
        return {
            "hardskills": set(),
            "experience": set(),
        }


def filter_softskills_from_skills(skills: list[str], ner_model) -> list[str]:
    """Filter dan hapus softskills dari daftar skills"""
    if not skills or not ner_model:
        return skills

    # Convert skills list menjadi text untuk di-process NER
    skills_text = " , ".join(skills)
    entities = extract_entities_from_text(skills_text, ner_model)

    # Filter out softskills - keep only detected hardskills
    detected_hardskills = entities.get("hardskills", set())

    filtered_skills = []
    for skill in skills:
        # Check if skill atau bagian dari skill ada di detected hardskills
        for hardskill in detected_hardskills:
            if skill.lower() in hardskill.lower() or hardskill.lower() in skill.lower():
                filtered_skills.append(skill)
                break

    return filtered_skills


def parse_experience_entities(experience_entities: set[str]) -> dict[str, int | None]:
    """
    Parse hasil NER experience menjadi minimum_experience dan maximum_experience.
    Support separator: '-', '–', 'sampai', 'to', 'hingga', '+'
    """
    min_exp = None
    max_exp = None

    for exp in experience_entities:
        # Hilangkan kata-kata non-angka
        exp_clean = (
            exp.replace("tahun", "")
            .replace("years", "")
            .replace("thn", "")
            .replace("year", "")
            .replace("+", "")
            .strip()
        )

        # Cek range dengan berbagai separator
        range_match = re.search(
            r"(\d+)\s*(?:-|–|sampai|to|hingga)\s*(\d+)", exp_clean, re.IGNORECASE
        )
        if range_match:
            min_exp = int(range_match.group(1))
            max_exp = int(range_match.group(2))
            break  # Ambil range pertama yang ditemukan

        # Cek single number dengan +
        plus_match = re.search(r"(\d+)\s*\+", exp_clean)
        if plus_match:
            min_exp = int(plus_match.group(1))
            max_exp = None  # Open ended
            break

        # Cek single number
        single_match = re.search(r"(\d+)", exp_clean)
        if single_match and min_exp is None:
            min_exp = int(single_match.group(1))

    return {
        "minimum_experience": min_exp,
        "maximum_experience": max_exp,
    }


def load_skills_dictionary():
    """Load skills dictionary dari file JSON"""
    try:
        dict_path = os.path.join(
            os.path.dirname(__file__), "dictionary", "skills_dictionary.json"
        )
        with open(dict_path, "r", encoding="utf-8") as f:
            skills_dict = json.load(f)
        return skills_dict
    except Exception:
        print("Warning: Skills dictionary tidak ditemukan, menggunakan mapping default")
        return {}


def map_skill_to_main_keyword(skill: str, skills_dict: dict) -> str:
    """Cek skill di kamus, jika ada return keyword utama, jika tidak return seadanya"""
    skill_lower = skill.strip().lower()

    # Jika dictionary kosong, return skill asli
    if not skills_dict:
        return skill

    for group in skills_dict.values():
        for main_keyword, variants in group.items():
            if skill_lower == main_keyword.lower() or skill_lower in [
                v.lower() for v in variants
            ]:
                return main_keyword
    return skill


def load_scraped_job_data():
    """Load job data dari scraped_job_data.json"""
    try:
        data_path = os.path.join(
            os.path.dirname(__file__), "data", "scraped_job_data.json"
        )

        if not os.path.exists(data_path):
            print(f"❌ File data tidak ditemukan: {data_path}")
            return {"result": []}

        print(f"📁 Loading job data dari: {data_path}")
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle berbagai format struktur data
        if isinstance(data, dict):
            if "result" in data:
                jobs = data["result"]
            elif "glints" in data or "kalibrr" in data:
                jobs = []
                jobs.extend(data.get("glints", []))
                jobs.extend(data.get("kalibrr", []))
            else:
                jobs = list(data.values())[0] if data else []
        elif isinstance(data, list):
            jobs = data
        else:
            jobs = []

        print(f"✅ Berhasil load {len(jobs)} job data")
        return {"result": jobs}

    except Exception as e:
        print(f"❌ Error loading job data: {e}")
        return {"result": []}


def process_glints_job(
    job: dict[str, any], ner_model, update_state_func=None
) -> dict[str, any]:
    """Process Glints job data dengan NER"""
    try:
        skills_dict = load_skills_dictionary()

        existing_skills = job.get("required_skills", [])
        filtered_skills = filter_softskills_from_skills(existing_skills, ner_model)

        description = job.get("job_description", "")
        description_entities = extract_entities_from_text(description, ner_model)
        hardskills_from_desc = description_entities["hardskills"]

        all_hardskills = set(filtered_skills)
        all_hardskills.update(hardskills_from_desc)

        mapped_skills = set()
        for skill in all_hardskills:
            mapped_skills.add(map_skill_to_main_keyword(skill, skills_dict))

        job["required_skills"] = list(mapped_skills)

        # Extract experience dari description
        experience_entities = description_entities["experience"]
        exp_result = parse_experience_entities(experience_entities)

        # Update experience fields jika tidak ada atau kosong
        if not job.get("minimum_experience") and exp_result["minimum_experience"]:
            job["minimum_experience"] = exp_result["minimum_experience"]
        if not job.get("maximum_experience") and exp_result["maximum_experience"]:
            job["maximum_experience"] = exp_result["maximum_experience"]

        return job
    except Exception as e:
        print(f"Error processing Glints job: {e}")
        return job


def process_kalibrr_job(job: dict[str, any], ner_model) -> dict[str, any]:
    """Process Kalibrr job data dengan NER"""
    try:
        skills_dict = load_skills_dictionary()

        description = job.get("job_description", "")
        description_entities = extract_entities_from_text(description, ner_model)
        hardskills_from_desc = description_entities["hardskills"]

        all_hardskills = set(hardskills_from_desc)
        experience_from_desc = description_entities["experience"]

        mapped_skills = set()
        for skill in all_hardskills:
            mapped_skills.add(map_skill_to_main_keyword(skill, skills_dict))

        # Combine dengan existing skills jika ada
        existing_skills = job.get("required_skills", [])
        if existing_skills:
            mapped_skills.update(existing_skills)

        job["required_skills"] = list(mapped_skills)

        exp_result = parse_experience_entities(experience_from_desc)

        # Update experience jika tidak ada atau lebih akurat dari NER
        if exp_result["minimum_experience"]:
            job["minimum_experience"] = exp_result["minimum_experience"]
        if exp_result["maximum_experience"]:
            job["maximum_experience"] = exp_result["maximum_experience"]

        return job
    except Exception as e:
        print(f"Error processing Kalibrr job: {e}")
        return job


def process_job_data_with_ner(
    job_data: dict[str, list[dict[str, any]]], ner_model
) -> list[dict[str, any]]:
    """Process job data berdasarkan source (glints/kalibrr) atau format umum"""
    processed_jobs = []

    # Handle format dengan source terpisah
    glints_data = job_data.get("glints", [])
    kalibrr_data = job_data.get("kalibrr", [])

    # Handle format umum
    result_data = job_data.get("result", [])

    if glints_data:
        print(f"Processing {len(glints_data)} Glints jobs...")
        for job in glints_data:
            try:
                processed_job = process_glints_job(job, ner_model)
                processed_jobs.append(processed_job)
            except Exception as e:
                print(f"Error processing Glints job: {e}")
                processed_jobs.append(job)

    if kalibrr_data:
        print(f"Processing {len(kalibrr_data)} Kalibrr jobs...")
        for job in kalibrr_data:
            try:
                processed_job = process_kalibrr_job(job, ner_model)
                processed_jobs.append(processed_job)
            except Exception as e:
                print(f"Error processing Kalibrr job: {e}")
                processed_jobs.append(job)

    if result_data and not glints_data and not kalibrr_data:
        print(f"Processing {len(result_data)} general format jobs...")
        for job in result_data:
            try:
                # Detect source jika ada field indicator
                if "source" in job:
                    if job["source"].lower() == "glints":
                        processed_job = process_glints_job(job, ner_model)
                    else:
                        processed_job = process_kalibrr_job(job, ner_model)
                else:
                    # Default processing
                    processed_job = process_kalibrr_job(job, ner_model)
                processed_jobs.append(processed_job)
            except Exception as e:
                print(f"Error processing job: {e}")
                processed_jobs.append(job)

    return processed_jobs


def extract_entities(text: str, ner_model, entity_type: str) -> list[str]:
    """Extract specific entity type dari text - untuk compatibility dengan test model"""
    entities = extract_entities_from_text(text, ner_model)

    if entity_type == "HARDSKILL":
        return list(entities["hardskills"])
    elif entity_type == "EXPERIENCE":
        return list(entities["experience"])
    else:
        return []
