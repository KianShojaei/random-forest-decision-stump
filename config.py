"""Global configuration for Random Forest with Decision Stumps."""

from pathlib import Path
from typing import Dict

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"

PRESET_DATASETS: Dict[str, Dict[str, str]] = {
    "heart_disease": {
        "name": "تشخیص بیماری قلبی (Heart Disease - ۲۴ نمونه، ۶ ویژگی بالینی)",
        "path": str(DATA_DIR / "heart_disease_diagnosis.csv"),
        "desc": "شامل ۶ ویژگی بالینی (ChestPain, BloodPressure, Cholesterol, FastingSugar, MaxHeartRate, ExerciseAngina) و کلاس هدف HeartDisease",
    },
    "credit_loan": {
        "name": "اعتبارسنجی وام بانکی (Credit Loan Approval - ۲۰ نمونه، ۶ ویژگی)",
        "path": str(DATA_DIR / "credit_loan_approval.csv"),
        "desc": "شامل ۶ ویژگی مالی و اعتباری جهت پیش‌بینی تایید یا رد وام (Approved / Rejected)",
    },
    "buys_computer": {
        "name": "پیش‌بینی خرید کامپیوتر (Buys Computer - ۱۴ نمونه، ۴ ویژگی)",
        "path": str(DATA_DIR / "buys_computer.csv"),
        "desc": "دیتاست کلاسیک شامل ۴ ویژگی (Age, Income, Student, CreditRating) و کلاس هدف BuysComputer",
    },
    "play_golf": {
        "name": "تصمیم‌گیری بازی گلف (Play Golf - ۱۴ نمونه، ۴ ویژگی)",
        "path": str(DATA_DIR / "play_golf.csv"),
        "desc": "شامل ۴ ویژگی آب‌وهوایی (Outlook, Temp, Humidity, Windy) و کلاس هدف PlayGolf",
    },
}
