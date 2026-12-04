<div align="center">

# 🌲 سامانه طبقه‌بندی جنگل تصادفی مبتنی بر درخت‌های تصمیم یک‌سطحی (Decision Stump Random Forest)
### Random Forest Ensemble Classifier using Decision Stumps (Bootstrap Bagging & Forest-RI)

**پیاده‌سازی کامل الگوریتم یادگیری گروهی Random Forest با پایه درخت‌های Decision Stump، نمونه‌برداری Bootstrap، انتخاب تصادفی زیرفضای ویژگی‌ها (Forest-RI)، رأی‌گیری اکثریت و ارزیابی جامع با Holdout و Stratified K-Fold**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Algorithm](https://img.shields.io/badge/Ensemble-Random%20Forest%20(Decision%20Stumps)-16A34A?style=for-the-badge)](https://github.com/)
[![Evaluation](https://img.shields.io/badge/Evaluation-Confusion%20Matrix%20%7C%20F--Beta%20%7C%20K--Fold-0EA5E9?style=for-the-badge)](https://github.com/)
[![Tests](https://img.shields.io/badge/pytest-6%20Passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](#-اجرای-تست‌های-خودکار-unit-tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](./LICENSE)

**توسعه‌دهنده:** [Kian Shojaei](https://github.com/KianShojaei) &nbsp;|&nbsp; **پروژه درس:** داده‌کاوی (Data Mining)

</div>

---

## 🎯 معرفی و هدف پروژه

روش‌های یادگیری گروهی (Ensemble Learning) با ترکیب پیش‌بینی‌های مجموعه‌ای از مدل‌های پایه ($M_1, M_2, \dots, M_k$) یک مدل تجمیعی قدرتمند ($M^*$) می‌سازند که دقت بالاتر و مقاومت بسیار بیشتری در برابر نویز و بیش‌برازش (Overfitting) نسبت به تک‌مدل‌ها دارد. در این میان، الگوریتم **جنگل تصادفی (Random Forest)** با ترکیب دو ایده کلیدی **تجمیع بوت‌استرپ (Bagging / Bootstrap Aggregation)** و **انتخاب تصادفی زیرمجموعه ویژگی‌ها در هر گره (Forest-RI / Random Input Selection)**، مجموعه‌ای از درخت‌های تصمیم متنوع و ناهمبسته ایجاد می‌کند.

در این پروژه، الگوریتم **Random Forest** با استفاده از **درخت‌های تصمیم یک‌سطحی (Decision Stumps — درخت‌های تصمیم با عمق ۱)** از پایه پیاده‌سازی شده است. هر Decision Stump به تنهایی یک یادگیرنده ضعیف (Weak Learner) است که تنها بر اساس یک ویژگی بهینه تصمیم‌گیری می‌کند؛ اما ترکیب ده‌ها Decision Stump متنوع در قالب یک جنگل تصادفی و تجمیع آرای آن‌ها با **رأی‌گیری اکثریت (Majority Voting)**، مرزهای تصمیم‌گیری غیرخطی و دقیقی را شکل می‌دهد. سامانه از هر تعداد ستون دلخواه پشتیبانی کرده و مدل را با ماتریس درهم‌ریختگی، دقت Out-of-Bag (OOB)، روش Holdout و اعتبارسنجی متقاطع طبقه‌بندی‌شده (Stratified $k$-Fold Cross-Validation) ارزیابی می‌کند.

---

## 🎥 ویدیوی دموی محیط برنامه (Project Demo Video)


https://github.com/user-attachments/assets/73fb3bf9-7303-4a86-9045-5160385928fd


در ویدیوی زیر می‌توانید نحوه کارکرد سامانه، ساخت جنگل تصادفی از Decision Stumpها، مقایسه دقت تک‌درخت با جنگل تصادفی، کالبدشکافی رأی تک‌تک درخت‌ها برای نمونه جدید و جداول ارزیابی را مشاهده فرمایید:

<div align="center">
  <video src="https://github.com/KianShojaei/random-forest-decision-stump/raw/main/Video/demo.mp4" width="95%" controls autoplay loop muted></video>
  <br/>
  <p>🎬 <b><a href="https://github.com/KianShojaei/random-forest-decision-stump/raw/main/Video/demo.mp4">▶️ مشاهده یا دانلود مستقیم ویدیوی دموی پروژه (Video/demo.mp4)</a></b></p>
</div>

---

## 📌 معماری کلان سیستم (System Architecture)

سامانه در ۴ لایه مستقل طراحی و پیاده‌سازی شده است:

```mermaid
flowchart TB
    subgraph L1["لایه اول: بارگذاری و افراز داده - src/data_loader.py"]
        direction LR
        A1["پارسر پویای CSV / TXT<br/>پشتیبانی از هر تعداد ستون"]
        A2["افراز Holdout و Stratified K-Fold<br/>حفظ توزیع کلاس‌ها در آموزش و آزمون"]
        A1 --> A2
    end

    subgraph L2["لایه دوم: یادگیرنده پایه Decision Stump - src/decision_stump.py"]
        direction LR
        B1["انتخاب تصادفی F ویژگی کاندیدا<br/>Forest-RI Feature Subspace"]
        B2["ارزیابی افراز روی F ویژگی<br/>کمینه‌سازی شاخص Gini یا Entropy"]
        B3["تشکیل درخت تصمیم با عمق ۱<br/>Root Split + Majority Class Leaves"]
        B1 --> B2 --> B3
    end

    subgraph L3["لایه سوم: موتور جنگل تصادفی و ارزیابی - src/random_forest.py & src/evaluator.py"]
        direction LR
        C1["نمونه‌برداری Bootstrap با جایگذاری<br/>ساخت k مجموعه آموزشی D_i و نمونه‌های OOB"]
        C2["تجمیع آرای k درخت Decision Stump<br/>Majority Voting & Feature Importance"]
        C3["محاسبه Confusion Matrix, Accuracy, OOB<br/>Sensitivity, Specificity, Precision, Recall, F-Beta"]
        C1 --> C2 --> C3
    end

    subgraph L4["لایه چهارم: داشبورد تعاملی - app.py & src/ui"]
        direction LR
        D1["مقایسه عملکرد Random Forest با Single Stump"]
        D2["مصورسازی تک‌تک Stumpهای جنگل و اهمیت ویژگی‌ها"]
        D3["فرم پیش‌بینی تعاملی با نمایش رأی هر درخت"]
    end

    L1 --> L2 --> L3 --> L4

    classDef loader fill:#fde68a,stroke:#b45309,stroke-width:2px,color:#1f2937
    classDef stump fill:#bfdbfe,stroke:#1d4ed8,stroke-width:2px,color:#1f2937
    classDef rf fill:#bbf7d0,stroke:#15803d,stroke-width:2px,color:#1f2937
    classDef ui fill:#ddd6fe,stroke:#6d28d9,stroke-width:2px,color:#1f2937

    class A1,A2 loader
    class B1,B2,B3 stump
    class C1,C2,C3 rf
    class D1,D2,D3 ui
```

---

## 📐 مبانی ریاضی الگوریتم Random Forest با Decision Stumps

### ۱. ساختار درخت تصمیم یک‌سطحی (Decision Stump)
یک **Decision Stump** یک درخت تصمیم با عمق ۱ ($d_{\max} = 1$) است که تنها یک ویژگی $A^*$ را در گره ریشه آزمایش می‌کند و بلافاصله در برگ‌های متصل به ریشه، برچسب کلاس را با رأی‌گیری اکثریت تعیین می‌نماید. بهترین ویژگی از میان $F$ ویژگی تصادفی کاندیدا با کمینه کردن شاخص ناخالصی جینی ($\text{Gini}_A(D)$) انتخاب می‌شود:

$$\text{Gini}(D) = 1 - \sum_{j=1}^{m} p_j^2, \qquad \text{Gini}_A(D) = \sum_{v} \frac{|D_v|}{|D|} \, \text{Gini}(D_v)$$

### ۲. ساخت جنگل تصادفی (Bootstrap Aggregation + Forest-RI)
1. **نمونه‌برداری بوت‌استرپ (Bootstrap Sampling):** در هر تکرار $i \in \{1, \dots, k\}$، یک مجموعه آموزشی $D_i$ به اندازه $d$ نمونه از طریق نمونه‌برداری تصادفی **با جایگذاری (With Replacement)** از $D$ ساخته می‌شود.
2. **انتخاب تصادفی ویژگی‌ها (Forest-RI):** برای ساخت درخت $M_i$ روی $D_i$، زیرمجموعه‌ای شامل $F$ ویژگی (به‌طور پیش‌فرض $F = \lfloor\sqrt{p}\rfloor$) به‌صورت تصادفی انتخاب شده و بهترین Decision Stump بر اساس آن ساخته می‌شود.
3. **رأی‌گیری اکثریت (Majority Voting):** برای یک نمونه جدید $\mathbf{x}$، هر درخت $M_i$ رأی خود را صادر کرده و کلاس نهایی با شمارش بیشترین رأی تعیین می‌شود:

$$M^*(\mathbf{x}) = \arg\max_{c \in \mathcal{C}} \sum_{i=1}^{k} \mathbb{I}\left(M_i(\mathbf{x}) = c\right)$$

### ۳. معیارهای ارزیابی عملکرد مدل (Evaluation Metrics)
بر اساس ماتریس درهم‌ریختگی شامل $TP, TN, FP, FN$ و کل نمونه‌ها $\text{All} = P + N$:

$$\text{Accuracy} = \frac{TP + TN}{\text{All}}, \qquad \text{Error Rate} = 1 - \text{Accuracy} = \frac{FP + FN}{\text{All}}$$

$$\text{Sensitivity (Recall)} = \frac{TP}{P} = \frac{TP}{TP + FN}, \qquad \text{Specificity} = \frac{TN}{N} = \frac{TN}{TN + FP}$$

$$\text{Precision} = \frac{TP}{TP + FP}, \qquad F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}, \qquad F_\beta = \frac{(1 + \beta^2) \times \text{Precision} \times \text{Recall}}{\beta^2 \times \text{Precision} + \text{Recall}}$$

---

## 🚀 راهنمای نصب و اجرا (Quickstart Guide)

```powershell
git clone https://github.com/KianShojaei/random-forest-decision-stump.git
cd random-forest-decision-stump

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest tests/ -v
streamlit run app.py
```

---

## 📜 مجوز انتشار (License)

این پروژه تحت مجوز **[MIT License](./LICENSE)** منتشر شده است.
