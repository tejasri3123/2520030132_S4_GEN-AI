
import os
import json
import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from google import genai
from google.genai import types


# 1. Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=API_KEY)


# 2. Load golden dataset
with open(BASE_DIR / "golden_set.json", "r", encoding="utf-8-sig") as file:
    golden_set = json.load(file)

print("=" * 60)
print("WEEK 20: PROMPT COMPARISON")
print("=" * 60)
print("Model:", MODEL_NAME)
print("Total questions:", len(golden_set))


# 3. Define prompting techniques

zero_shot_prompt = """
Answer the following question clearly and accurately.
Keep your answer concise.

Question:
{question}
"""

few_shot_prompt = """
Answer the question clearly and accurately.
Follow the examples below.

Example 1:
Question: What is supervised learning?
Answer: Supervised learning is a machine learning method
where a model learns from labelled training data.

Example 2:
Question: What is overfitting?
Answer: Overfitting happens when a model learns training
data too closely and performs poorly on unseen data.

Now answer this question:

Question:
{question}
"""

role_prompt = """
You are an expert in Generative AI, Large Language Models,
and Natural Language Processing.

Provide a technically accurate, clear and concise answer.
Explain important technical terms where necessary.

Question:
{question}
"""

techniques = {
    "Zero-shot": zero_shot_prompt,
    "Few-shot": few_shot_prompt,
    "Role prompting": role_prompt
}


# 4. Generate answer using Gemini API

def generate_answer(prompt):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0
        )
    )

    return response.text.strip() if response.text else ""


# 5. Calculate keyword matching score

def calculate_keyword_score(answer, keywords):
    if not keywords:
        return 0.0

    answer_lower = answer.lower()

    matched_keywords = sum(
        1 for keyword in keywords
        if keyword.lower() in answer_lower
    )

    score = (matched_keywords / len(keywords)) * 100

    return score


# 6. Evaluate all questions

evaluation_results = []

for index, item in enumerate(golden_set, start=1):

    question_id = item["id"]
    question = item["question"]
    expected_answer = item["expected_answer"]
    keywords = item["keywords"]

    print(f"\nQuestion {index}/{len(golden_set)}: {question_id}")
    print(question)

    for technique_name, prompt_template in techniques.items():

        prompt = prompt_template.format(question=question)

        try:
            generated_answer = generate_answer(prompt)

            score = calculate_keyword_score(
                generated_answer,
                keywords
            )

            print(f"{technique_name}: {score:.2f}%")

            evaluation_results.append({
                "Technique": technique_name,
                "Question ID": question_id,
                "Question": question,
                "Expected Answer": expected_answer,
                "Generated Answer": generated_answer,
                "Keyword Score (%)": round(score, 2)
            })

            time.sleep(5)

        except Exception as error:

            print(f"Error in {technique_name}: {error}")

            evaluation_results.append({
                "Technique": technique_name,
                "Question ID": question_id,
                "Question": question,
                "Expected Answer": expected_answer,
                "Generated Answer": f"ERROR: {error}",
                "Keyword Score (%)": 0.0
            })


# 7. Create results DataFrame

results_df = pd.DataFrame(evaluation_results)


# 8. Calculate summary

summary_df = (
    results_df.groupby("Technique")
    .agg(
        Total_Questions=("Question ID", "count"),
        Full_Keyword_Matches=(
            "Keyword Score (%)",
            lambda scores: (scores == 100).sum()
        ),
        Average_Score=("Keyword Score (%)", "mean")
    )
    .reset_index()
)

summary_df["Average_Score"] = summary_df["Average_Score"].round(2)

print("\n")
print("=" * 60)
print("PROMPT COMPARISON SUMMARY")
print("=" * 60)

print(summary_df.to_string(index=False))


# 9. Save CSV files

summary_df.to_csv(
    BASE_DIR / "prompt_comparison_summary.csv",
    index=False
)

results_df.to_csv(
    BASE_DIR / "prompt_evaluation_results.csv",
    index=False
)

print("\nCSV reports saved successfully!")


# 10. Create comparison graph

plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Technique"],
    summary_df["Average_Score"]
)

plt.title("Zero-shot vs Few-shot vs Role Prompting")
plt.xlabel("Prompting Technique")
plt.ylabel("Average Keyword Score (%)")
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "prompt_comparison.png",
    dpi=300
)

print("Comparison graph saved successfully!")

plt.show()

print("\nWEEK 20 PROMPT COMPARISON COMPLETED!")
