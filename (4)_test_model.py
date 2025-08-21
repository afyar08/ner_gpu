import json
import os
from datetime import datetime

from tqdm import tqdm

from ner_functions import (
    extract_entities_from_text,
    filter_softskills_from_skills,
    load_ner_model,
    load_scraped_job_data,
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


def test_glints_job(job: dict[str, any], ner_model) -> dict[str, any]:
    """Test NER pada Glints job dengan logic khusus"""
    try:
        # Copy original job data
        processed_job = job.copy()

        # Extract entities dari job_description
        description = job.get("job_description", "")
        description_entities = extract_entities_from_text(description, ner_model)

        # Filter hardskills dari existing required_skills
        existing_skills = job.get("required_skills", [])
        filtered_hardskills = filter_softskills_from_skills(existing_skills, ner_model)

        # Add new keys untuk comparison - Glints specific
        processed_job["ner_results"] = {
            "source": "glints",
            "hardskills_from_required_skills": filtered_hardskills,
            "hardskills_from_job_description": list(description_entities["hardskills"]),
            # Note: Experience detection dari description tidak diterapkan untuk Glints
            "experience_from_job_description": list(description_entities["experience"]),
            "note": "Glints: Skills dari required_skills + job_description, experience tidak dimodifikasi",
        }

        return processed_job

    except Exception as e:
        print(f"Error processing Glints job: {e}")
        processed_job = job.copy()
        processed_job["ner_results"] = {
            "source": "glints",
            "hardskills_from_required_skills": [],
            "hardskills_from_job_description": [],
            "experience_from_job_description": [],
            "error": str(e),
        }
        return processed_job


def test_kalibrr_job(job: dict[str, any], ner_model) -> dict[str, any]:
    """Test NER pada Kalibrr job dengan logic khusus"""
    try:
        # Copy original job data
        processed_job = job.copy()

        # Extract entities dari job_description
        description = job.get("job_description", "")
        description_entities = extract_entities_from_text(description, ner_model)

        # Untuk Kalibrr, fokus pada job_description
        # Filter existing required_skills jika ada
        existing_skills = job.get("required_skills", [])
        filtered_hardskills = (
            filter_softskills_from_skills(existing_skills, ner_model)
            if existing_skills
            else []
        )

        # Add new keys untuk comparison - Kalibrr specific
        processed_job["ner_results"] = {
            "source": "kalibrr",
            "hardskills_from_required_skills": filtered_hardskills,
            "hardskills_from_job_description": list(description_entities["hardskills"]),
            "experience_from_job_description": list(description_entities["experience"]),
            "note": "Kalibrr: Skills dari job_description (primary) + existing skills, experience dari job_description",
        }

        return processed_job

    except Exception as e:
        print(f"Error processing Kalibrr job: {e}")
        processed_job = job.copy()
        processed_job["ner_results"] = {
            "source": "kalibrr",
            "hardskills_from_required_skills": [],
            "hardskills_from_job_description": [],
            "experience_from_job_description": [],
            "error": str(e),
        }
        return processed_job


def test_model_on_job_data():
    """Test NER model pada job data dengan logic berbeda untuk Glints vs Kalibrr"""

    print("🚀 Starting NER Model Testing...")

    # Load NER model
    ner_model = load_ner_model()
    if not ner_model:
        print("❌ Failed to load NER model")
        return

    # Load job data
    job_data = load_scraped_job_data()
    jobs = job_data.get("result", [])

    if not jobs:
        print("❌ No job data found")
        return

    print(f"📊 Testing model on {len(jobs)} jobs...")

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

    for job in tqdm(jobs, desc="Testing jobs with source-specific logic"):
        source = detect_job_source(job)

        if source == "glints":
            processed_job = test_glints_job(job, ner_model)
        elif source == "kalibrr":
            processed_job = test_kalibrr_job(job, ner_model)
        else:
            # Default to Kalibrr logic for unknown sources
            processed_job = test_kalibrr_job(job, ner_model)
            processed_job["ner_results"]["source"] = "unknown"
            processed_job["ner_results"][
                "note"
            ] = "Unknown source: defaulted to Kalibrr logic"

        processed_jobs.append(processed_job)

    # Create test_result folder if not exists
    test_result_dir = os.path.join(os.path.dirname(__file__), "test_result")
    os.makedirs(test_result_dir, exist_ok=True)

    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_filename = f"ner_test_results_{timestamp}.json"
    result_path = os.path.join(test_result_dir, result_filename)

    # Save results
    result_data = {
        "test_info": {
            "total_jobs": len(jobs),
            "processed_jobs": len(processed_jobs),
            "test_date": datetime.now().isoformat(),
            "model_path": "training_result/model-best",
            "job_sources": {
                "glints": glints_count,
                "kalibrr": kalibrr_count,
                "unknown": unknown_count,
            },
            "logic_applied": {
                "glints": "Skills dari required_skills + job_description",
                "kalibrr": "Skills + experience dari job_description",
            },
        },
        "results": processed_jobs,
    }

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Test results saved to: {result_path}")

    # Print summary statistics
    print_test_summary(processed_jobs)

    return result_path


def print_test_summary(processed_jobs):
    """Print summary statistics dari test results berdasarkan source"""

    print("\n📊 TEST SUMMARY:")
    print("=" * 60)

    total_jobs = len(processed_jobs)

    # Count statistics by source
    glints_stats = {
        "total": 0,
        "with_original_skills": 0,
        "with_filtered_skills": 0,
        "with_desc_hardskills": 0,
        "with_desc_experience": 0,
        "total_original_skills": 0,
        "total_filtered_skills": 0,
        "total_desc_hardskills": 0,
        "total_desc_experience": 0,
    }

    kalibrr_stats = glints_stats.copy()
    unknown_stats = glints_stats.copy()

    for job in processed_jobs:
        ner_results = job.get("ner_results", {})
        source = ner_results.get("source", "unknown")

        # Select appropriate stats dict
        if source == "glints":
            stats = glints_stats
        elif source == "kalibrr":
            stats = kalibrr_stats
        else:
            stats = unknown_stats

        stats["total"] += 1

        original_skills = job.get("required_skills", [])
        filtered_skills = ner_results.get("hardskills_from_required_skills", [])
        desc_hardskills = ner_results.get("hardskills_from_job_description", [])
        desc_experience = ner_results.get("experience_from_job_description", [])

        # Count jobs with data
        if original_skills:
            stats["with_original_skills"] += 1
            stats["total_original_skills"] += len(original_skills)

        if filtered_skills:
            stats["with_filtered_skills"] += 1
            stats["total_filtered_skills"] += len(filtered_skills)

        if desc_hardskills:
            stats["with_desc_hardskills"] += 1
            stats["total_desc_hardskills"] += len(desc_hardskills)

        if desc_experience:
            stats["with_desc_experience"] += 1
            stats["total_desc_experience"] += len(desc_experience)

    # Print summary
    print(f"Total Jobs Processed: {total_jobs}")

    for source_name, stats in [
        ("GLINTS", glints_stats),
        ("KALIBRR", kalibrr_stats),
        ("UNKNOWN", unknown_stats),
    ]:
        if stats["total"] > 0:
            print(f"\n{source_name} JOBS ({stats['total']} jobs):")
            print(
                f"  Jobs with Original Skills: {stats['with_original_skills']} ({stats['with_original_skills']/stats['total']*100:.1f}%)"
            )
            print(
                f"  Jobs with Filtered Hardskills: {stats['with_filtered_skills']} ({stats['with_filtered_skills']/stats['total']*100:.1f}%)"
            )
            print(
                f"  Jobs with Description Hardskills: {stats['with_desc_hardskills']} ({stats['with_desc_hardskills']/stats['total']*100:.1f}%)"
            )
            print(
                f"  Jobs with Description Experience: {stats['with_desc_experience']} ({stats['with_desc_experience']/stats['total']*100:.1f}%)"
            )

            print(f"  Total Original Skills: {stats['total_original_skills']}")
            print(f"  Total Filtered Hardskills: {stats['total_filtered_skills']}")
            print(f"  Total Description Hardskills: {stats['total_desc_hardskills']}")
            print(f"  Total Description Experience: {stats['total_desc_experience']}")

            if stats["total_original_skills"] > 0:
                retention_rate = (
                    stats["total_filtered_skills"] / stats["total_original_skills"]
                ) * 100
                print(
                    f"  Skill Retention Rate: {retention_rate:.1f}% (filtered/original)"
                )


def show_sample_results(result_path, num_samples=3):
    """Show sample results untuk preview berdasarkan source"""

    print(f"\n🔍 SAMPLE RESULTS (showing {num_samples} jobs per source):")
    print("=" * 60)

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])

    # Group by source
    glints_jobs = [
        job for job in results if job.get("ner_results", {}).get("source") == "glints"
    ]
    kalibrr_jobs = [
        job for job in results if job.get("ner_results", {}).get("source") == "kalibrr"
    ]
    unknown_jobs = [
        job for job in results if job.get("ner_results", {}).get("source") == "unknown"
    ]

    for source_name, jobs in [
        ("GLINTS", glints_jobs),
        ("KALIBRR", kalibrr_jobs),
        ("UNKNOWN", unknown_jobs),
    ]:
        if jobs:
            print(f"\n{source_name} SAMPLE JOBS:")
            print("-" * 40)

            for i, job in enumerate(jobs[:num_samples]):
                print(f"\n--- {source_name} Job {i+1} ---")
                print(f"Title: {job.get('job_title', 'N/A')}")
                print(f"Company: {job.get('company_name', 'N/A')}")
                print(f"URL: {job.get('job_url', 'N/A')}")

                # Original data
                original_skills = job.get("required_skills", [])
                original_min_exp = job.get("minimum_experience", "N/A")
                original_max_exp = job.get("maximum_experience", "N/A")

                print(f"\nOriginal Data:")
                print(f"  Required Skills: {original_skills}")
                print(f"  Experience: {original_min_exp}-{original_max_exp}")

                # NER results
                ner_results = job.get("ner_results", {})
                filtered_skills = ner_results.get("hardskills_from_required_skills", [])
                desc_hardskills = ner_results.get("hardskills_from_job_description", [])
                desc_experience = ner_results.get("experience_from_job_description", [])

                print(f"\nNER Results:")
                print(f"  Hardskills from Required Skills: {filtered_skills}")
                print(f"  Hardskills from Description: {desc_hardskills}")
                print(f"  Experience from Description: {desc_experience}")
                print(f"  Note: {ner_results.get('note', 'N/A')}")


if __name__ == "__main__":
    # Run the test
    result_path = test_model_on_job_data()

    if result_path:
        # Show sample results
        show_sample_results(result_path, num_samples=3)

        print(f"\n✅ Complete! Full results saved in: {result_path}")
        print(
            "🔍 Check the file to see detailed comparison with source-specific logic applied"
        )
