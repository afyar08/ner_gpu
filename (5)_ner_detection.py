import json
import os
import re
import time
from datetime import datetime

from tqdm import tqdm

from ner_functions import (
    extract_entities_from_text,
    filter_softskills_from_skills,
    load_ner_model,
    load_scraped_job_data,
    load_skills_dictionary,
    map_skill_to_main_keyword,
)


def detect_job_source(job: dict[str, any]) -> str:
    """Detect job source berdasarkan job URL"""
    job_url = job.get("job_url", "").lower()

    if "glints" in job_url:
        return "glints"
    elif "kalibrr" in job_url:
        return "kalibrr"
    else:
        # Default fallback jika tidak terdeteksi
        return "unknown"


def parse_experience_entities_advanced(
    experience_entities: set[str],
) -> dict[str, int | None]:
    """
    Parse hasil NER experience dengan deteksi min/max dari multiple experience.
    Ambil angka terendah sebagai min dan tertinggi sebagai max.
    """
    all_numbers = []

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

        # Extract semua angka dari text experience
        numbers = re.findall(r"\d+", exp_clean)
        for num in numbers:
            all_numbers.append(int(num))

    if not all_numbers:
        return {
            "minimum_experience": None,
            "maximum_experience": None,
        }

    # Ambil terendah sebagai min dan tertinggi sebagai max
    min_exp = min(all_numbers)
    max_exp = max(all_numbers) if len(all_numbers) > 1 else None

    # Jika hanya ada satu angka, set max = None (open ended)
    if min_exp == max_exp:
        max_exp = None

    return {
        "minimum_experience": min_exp,
        "maximum_experience": max_exp,
    }


def process_glints_job(
    job: dict[str, any], ner_model, skills_dict: dict
) -> dict[str, any]:
    """
    Process Glints job dengan logic khusus:
    1. Deteksi hardskill di required_skills
    2. Deteksi hardskill di job_description
    """
    try:
        # 1. Process existing required_skills - filter softskills untuk keep only hardskills
        existing_skills = job.get("required_skills", [])
        if existing_skills:
            filtered_skills = filter_softskills_from_skills(existing_skills, ner_model)
        else:
            filtered_skills = []

        # 2. Extract hardskills dari job_description
        description = job.get("job_description", "")
        description_entities = extract_entities_from_text(description, ner_model)
        hardskills_from_desc = description_entities["hardskills"]

        # 3. Combine hardskills dari required_skills dan description
        all_hardskills = set(filtered_skills)
        all_hardskills.update(hardskills_from_desc)

        # 4. Map skills ke main keywords
        mapped_skills = set()
        for skill in all_hardskills:
            mapped_skill = map_skill_to_main_keyword(skill, skills_dict)
            mapped_skills.add(mapped_skill)

        # 5. Update required_skills dengan hasil gabungan
        job["required_skills"] = list(mapped_skills)

        # Note: Untuk Glints, experience tidak dimodifikasi dari job_description
        # karena biasanya sudah ada di field terpisah

        return job

    except Exception as e:
        print(f"Error processing Glints job: {e}")
        return job


def process_kalibrr_job(
    job: dict[str, any], ner_model, skills_dict: dict
) -> dict[str, any]:
    """
    Process Kalibrr job dengan logic khusus:
    1. Deteksi hardskill di job_description
    2. Deteksi experience di job_description
    """
    try:
        # 1. Extract entities dari job_description
        description = job.get("job_description", "")
        description_entities = extract_entities_from_text(description, ner_model)

        # 2. Get hardskills from description
        hardskills_from_desc = description_entities["hardskills"]

        # 3. Combine dengan existing required_skills jika ada
        existing_skills = job.get("required_skills", [])
        all_hardskills = set(hardskills_from_desc)
        if existing_skills:
            all_hardskills.update(existing_skills)

        # 4. Map skills ke main keywords
        mapped_skills = set()
        for skill in all_hardskills:
            mapped_skill = map_skill_to_main_keyword(skill, skills_dict)
            mapped_skills.add(mapped_skill)

        # 5. Update required_skills
        job["required_skills"] = list(mapped_skills)

        # 6. Process experience dari job_description
        experience_entities = description_entities["experience"]
        if experience_entities:
            exp_result = parse_experience_entities_advanced(experience_entities)

            # Update experience fields jika terdeteksi dari description
            if exp_result["minimum_experience"] is not None:
                job["minimum_experience"] = exp_result["minimum_experience"]
            if exp_result["maximum_experience"] is not None:
                job["maximum_experience"] = exp_result["maximum_experience"]

        return job

    except Exception as e:
        print(f"Error processing Kalibrr job: {e}")
        return job


def process_job_with_ner(
    job: dict[str, any], ner_model, skills_dict: dict
) -> dict[str, any]:
    """Process single job dengan NER berdasarkan source detection"""

    # Detect job source
    source = detect_job_source(job)

    if source == "glints":
        return process_glints_job(job, ner_model, skills_dict)
    elif source == "kalibrr":
        return process_kalibrr_job(job, ner_model, skills_dict)
    else:
        # Fallback ke Kalibrr logic untuk unknown source
        return process_kalibrr_job(job, ner_model, skills_dict)


def process_all_jobs_with_ner():
    """Process semua job data dengan NER - hasil akhir tanpa key tambahan"""

    print("🚀 Starting NER Detection Processing...")

    # Load NER model
    ner_model = load_ner_model()
    if not ner_model:
        print("❌ Failed to load NER model")
        return None

    # Load skills dictionary
    skills_dict = load_skills_dictionary()
    print(f"📚 Skills dictionary loaded: {len(skills_dict)} categories")

    # Load job data
    job_data = load_scraped_job_data()
    jobs = job_data.get("result", [])

    if not jobs:
        print("❌ No job data found")
        return None

    print(f"📊 Processing {len(jobs)} jobs with NER...")

    # Count jobs by source
    glints_count = 0
    kalibrr_count = 0
    unknown_count = 0

    for job in jobs:
        source = detect_job_source(job)
        if source == "glints":
            glints_count += 1
        elif source == "kalibrr":
            kalibrr_count += 1
        else:
            unknown_count += 1

    print(f"📊 Job sources detected:")
    print(f"  Glints: {glints_count} jobs")
    print(f"  Kalibrr: {kalibrr_count} jobs")
    print(f"  Unknown: {unknown_count} jobs")

    # Process each job
    processed_jobs = []

    for job in tqdm(jobs, desc="Processing jobs with NER"):
        processed_job = process_job_with_ner(job, ner_model, skills_dict)
        processed_jobs.append(processed_job)

    # Create output folder if not exists
    output_dir = os.path.join(os.path.dirname(__file__), "final_detection_result")
    os.makedirs(output_dir, exist_ok=True)

    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"jobs_with_ner_{timestamp}.json"
    output_path = os.path.join(output_dir, output_filename)

    # Save results - format sama seperti input tapi sudah di-enhance dengan NER
    output_data = {
        "processing_info": {
            "total_jobs": len(jobs),
            "processed_jobs": len(processed_jobs),
            "processing_date": datetime.now().isoformat(),
            "model_used": "training_result/model-best",
            "skills_dictionary_categories": len(skills_dict),
            "job_sources": {
                "glints": glints_count,
                "kalibrr": kalibrr_count,
                "unknown": unknown_count,
            },
        },
        "result": processed_jobs,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Processing complete! Results saved to: {output_path}")

    # Print summary
    print_processing_summary(jobs, processed_jobs)

    return output_path


def print_processing_summary(original_jobs, processed_jobs):
    """Print summary statistics dari processing"""

    print("\n📊 PROCESSING SUMMARY:")
    print("=" * 60)

    total_jobs = len(processed_jobs)

    # Count changes in required_skills by source
    glints_skills_modified = 0
    kalibrr_skills_modified = 0
    glints_exp_modified = 0
    kalibrr_exp_modified = 0

    original_skills_total = 0
    new_skills_total = 0

    for i, (original, processed) in enumerate(zip(original_jobs, processed_jobs)):
        source = detect_job_source(processed)

        original_skills = original.get("required_skills", [])
        new_skills = processed.get("required_skills", [])

        original_skills_total += len(original_skills)
        new_skills_total += len(new_skills)

        # Check if skills were modified
        if set(original_skills) != set(new_skills):
            if source == "glints":
                glints_skills_modified += 1
            elif source == "kalibrr":
                kalibrr_skills_modified += 1

        # Check if experience was modified
        original_min = original.get("minimum_experience")
        original_max = original.get("maximum_experience")
        new_min = processed.get("minimum_experience")
        new_max = processed.get("maximum_experience")

        if original_min != new_min or original_max != new_max:
            if source == "glints":
                glints_exp_modified += 1
            elif source == "kalibrr":
                kalibrr_exp_modified += 1

    print(f"Total Jobs Processed: {total_jobs}")
    print(f"\nModifications by Source:")
    print(f"  Glints - Skills Modified: {glints_skills_modified}")
    print(f"  Glints - Experience Modified: {glints_exp_modified}")
    print(f"  Kalibrr - Skills Modified: {kalibrr_skills_modified}")
    print(f"  Kalibrr - Experience Modified: {kalibrr_exp_modified}")

    print(f"\nSkills Statistics:")
    print(f"Original Total Skills: {original_skills_total}")
    print(f"Processed Total Skills: {new_skills_total}")

    if original_skills_total > 0:
        change_rate = (
            (new_skills_total - original_skills_total) / original_skills_total
        ) * 100
        print(f"Skills Change Rate: {change_rate:+.1f}%")


def show_sample_changes(output_path, num_samples=5):
    """Show sample perubahan untuk preview berdasarkan source"""

    print(f"\n🔍 SAMPLE CHANGES (showing {num_samples} jobs):")
    print("=" * 60)

    with open(output_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Load original data untuk comparison
    original_data = load_scraped_job_data()
    original_jobs = original_data.get("result", [])

    processed_jobs = data.get("result", [])

    shown_count = 0
    for i, (original, processed) in enumerate(zip(original_jobs, processed_jobs)):
        if shown_count >= num_samples:
            break

        # Check if there are any changes
        original_skills = original.get("required_skills", [])
        new_skills = processed.get("required_skills", [])

        original_min = original.get("minimum_experience")
        original_max = original.get("maximum_experience")
        new_min = processed.get("minimum_experience")
        new_max = processed.get("maximum_experience")

        has_changes = (
            set(original_skills) != set(new_skills)
            or original_min != new_min
            or original_max != new_max
        )

        if has_changes:
            source = detect_job_source(processed)

            print(
                f"\n--- Job {shown_count + 1} (Index {i}) - Source: {source.upper()} ---"
            )
            print(f"Title: {processed.get('job_title', 'N/A')}")
            print(f"Company: {processed.get('company_name', 'N/A')}")
            print(f"URL: {processed.get('job_url', 'N/A')}")

            print(f"\nSkills Changes:")
            print(f"  Before: {original_skills}")
            print(f"  After:  {new_skills}")

            print(f"\nExperience Changes:")
            print(f"  Before: {original_min}-{original_max}")
            print(f"  After:  {new_min}-{new_max}")

            shown_count += 1


def main():
    """Main function untuk NER detection processing"""
    start_time = time.time()

    # Process all jobs
    output_path = process_all_jobs_with_ner()

    if output_path:
        # Show sample changes
        show_sample_changes(output_path, num_samples=5)

        print(f"\n✅ Complete! Enhanced job data saved in: {output_path}")
        print(
            "🔍 Data structure sama seperti input tapi required_skills dan experience sudah di-enhance dengan NER"
        )

    elapsed = time.time() - start_time
    print(f"\n⏱️ Total processing time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
