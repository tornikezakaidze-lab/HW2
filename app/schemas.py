from enum import Enum
from pydantic import BaseModel, Field


class Category(str, Enum):
    LEAVE = "შვებულება"
    SALARY = "ხელფასი"
    BENEFITS = "ბენეფიტები"
    OTHER = "სხვა"


class Classification(BaseModel):
    reasoning: str = Field(
        description="მოკლე დასაბუთება ერთი წინადადებით, რატომ მიეკუთვნება კითხვა ამ კატეგორიას."
    )
    category: Category = Field(
        description="HR კითხვის კატეგორია ოთხი დაშვებული ვარიანტიდან."
    )
    confidence: float = Field(
        description="მოდელის სანდოობა საკუთარ პასუხში 0.0-დან 1.0-მდე."
    )