import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from app.schemas import Classification

# ვტვირთავთ ცვლადებს .env ფაილიდან (სადაც GEMINI_API_KEY ინახება)
load_dotenv()

# ვქმნით კლიენტს Google AI Studio-ს გასაღებით
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ვუთითებთ მოდელს
MODEL = "gemini-3.5-flash-lite"


def classify(question: str, system_prompt: str, retries: int = 2) -> Classification:
    """აგზავნის HR კითხვას მოდელთან და აბრუნებს ვალიდირებულ Classification ობიექტს."""
    last_error = None

    for attempt in range(retries + 1):
        # 1. მომხმარებლის ტექსტს ვსვამთ <კითხვა> ტეგებში (Prompt Injection-ისგან დასაცავად)
        wrapped_question = f"<კითხვა>\n{question}\n</კითხვა>"

        # 2. ვაგზავნით მოთხოვნას სტრუქტურირებული JSON პასუხის მოთხოვნით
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

        # 3. ვამოწმებთ, რომ პასუხი ზუსტად ემთხვევა Pydantic სქემას
        try:
            result = Classification.model_validate_json(response.text)
        except ValidationError as error:
            last_error = error
            continue

        # 4. ვამოწმებთ ბიზნეს-წესს: confidence უნდა იყოს 0-დან 1-მდე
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