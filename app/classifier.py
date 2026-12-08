import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from app.schemas import Classification

# ვტვირთავთ ცვლადებს .env ფაილიდან (სადაც GEMINI_API_KEY ინახება)
load_dotenv()

# ვქმნით კლიენტს Google AI Studio-ს გასაღებით
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ვიყენებთ მითითებულ მოდელს
MODEL = "gemini-3.5-flash-lite"


def classify(question: str, system_prompt: str, retries: int = 4) -> Classification:
    """აგზავნის HR კითხვას მოდელთან და აბრუნებს ვალიდირებულ Classification ობიექტს."""
    last_error = None

    for attempt in range(retries + 1):
        wrapped_question = f"<კითხვა>\n{question}\n</კითხვა>"

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=wrapped_question,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=Classification,
                ),
            )
        except (errors.ServerError, errors.ClientError) as api_error:
            last_error = api_error
            wait_seconds = 2 * (attempt + 1)
            print(f"  [სერვერი დროებით დაკავებულია, ველოდებით {wait_seconds} წამს...]")
            time.sleep(wait_seconds)
            continue

        try:
            result = Classification.model_validate_json(response.text)
        except ValidationError as error:
            last_error = error
            continue

        if not 0.0 <= result.confidence <= 1.0:
            last_error = ValueError(f"არასწორი confidence მნიშვნელობა: {result.confidence}")
            continue

        return result

    raise RuntimeError(f"კლასიფიკაცია ვერ მოხერხდა {retries + 1} ცდის შემდეგ: {last_error}")


if __name__ == "__main__":
    test_prompt = (
        "შენ ხარ HR ასისტენტი. დაადგინე კითხვის კატეგორია: "
        "შვებულება, ხელფასი, ბენეფიტები ან სხვა."
    )
    sample_question = "რამდენი დღე ანაზღაურებადი შვებულება მეკუთვნის წელიწადში?"

    classification = classify(sample_question, test_prompt)
    print("კითხვა:", sample_question)
    print("კატეგორია:", classification.category.value)
    print("სანდოობა:", classification.confidence)
    print("დასაბუთება:", classification.reasoning)