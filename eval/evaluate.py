import csv
import json
from pathlib import Path

from app.classifier import classify

EXAMPLES_PATH = Path("eval/examples.jsonl")
PROMPTS_DIR = Path("prompts")
RESULTS_PATH = Path("eval/results.csv")

def run_evaluation():
    # 1. ვკითხულობთ 10 სატესტო კითხვას examples.jsonl ფაილიდან
    examples = [
        json.loads(line)
        for line in EXAMPLES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    prompt_files = sorted(PROMPTS_DIR.glob("*.txt"))
    summary_table = []
    all_rows = []

    print(f"იწყება შეფასება {len(examples)} კითხვაზე და {len(prompt_files)} პრომპტზე...\n")

    # 2. თითოეული პრომპტისთვის ვუშვებთ 10-ვე კითხვას
    for prompt_file in prompt_files:
        prompt_name = prompt_file.stem
        prompt_text = prompt_file.read_text(encoding="utf-8")
        correct_count = 0
        mistakes = []

        for idx, example in enumerate(examples, start=1):
            question = example["text"]
            expected = example["label"]

            result = classify(question, prompt_text)
            predicted = result.category.value
            is_correct = predicted == expected

            if is_correct:
                correct_count += 1
            else:
                mistakes.append(
                    f"  - კითხვა #{idx}: '{question}'\n"
                    f"    მოსალოდნელი: {expected} | მოდელის პასუხი: {predicted} (სანდოობა: {result.confidence})\n"
                    f"    დასაბუთება: {result.reasoning}"
                )

            # ვინახავთ თითოეულ შედეგს CSV ცხრილისთვის
            all_rows.append({
                "prompt_version": prompt_name,
                "question": question,
                "expected_label": expected,
                "predicted_label": predicted,
                "is_correct": is_correct,
                "confidence": result.confidence,
                "reasoning": result.reasoning,
            })

        summary_table.append((prompt_name, correct_count, len(examples), mistakes))

# 3. ვწერთ დეტალურ შედეგებს eval/results.csv ფაილში
    with RESULTS_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "prompt_version",
                "question",
                "expected_label",
                "predicted_label",
                "is_correct",
                "confidence",
                "reasoning",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    # 4. ვბეჭდავთ შემაჯამებელ ცხრილს და შეცდომების ანალიზს
    print("=" * 45)
    print(f"{'პრომპტის ვერსია':<28} | {'სწორი პასუხი'}")
    print("-" * 45)
    for name, correct, total, _ in summary_table:
        print(f"{name:<28} | {correct}/{total}")
    print("=" * 45)

    print("\nშეცდომების დეტალური ანალიზი:")
    for name, _, _, mistakes in summary_table:
        print(f"\n[{name}]")
        if not mistakes:
            print("  შეცდომა არ დაფიქსირდა!")
        else:
            for m in mistakes:
                print(m)


if __name__ == "__main__":
    run_evaluation()