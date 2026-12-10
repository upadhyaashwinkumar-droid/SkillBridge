# SkillBridge – Student Academic Intelligence System

An AI-powered academic intelligence system built using **Agentic RAG (Retrieval-Augmented Generation)** to help analyze student performance, monitor academic progress, and answer questions using structured academic data and institutional policy documents.

## Overview

SkillBridge combines structured data analysis with document retrieval to provide meaningful academic insights.

It processes student records, calculates academic performance indicators, retrieves relevant policy information, and generates answers to student-related academic queries.

## Key Features

- **Student Performance Analysis:** Calculates student grades using assessment records.
- **Attendance Monitoring:** Computes weighted attendance and checks attendance requirements.
- **Academic Alerts:** Identifies students who may require academic attention based on performance and attendance.
- **Policy-Based Question Answering:** Retrieves relevant information from academic policy documents.
- **AI Assistant:** Provides natural-language answers supported by retrieved policy documents. Student records are displayed as sortable tables, while policy answers remain explanatory text.
- **Interactive Dashboard:** Displays academic insights, student summaries, progress indicators, and alerts.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Vector Search | FAISS |
| Embeddings | Google Gemini Embeddings |
| AI Integration | Gemini API |
| Environment Management | Python Virtual Environment |
| Version Control | Git and GitHub |

## System Architecture

```text
       Academic Data (CSV)
                |
                v
       Structured Data Engine
                |
                v
       Grade & Attendance Analysis
                |
                v
          Academic Insights
                |
                v
          Streamlit Dashboard


       Policy Documents (MD)
                |
                v
        Text Embedding Model
                |
                v
          FAISS Vector Index
                |
                v
          Relevant Retrieval
                |
                v
          AI Answer Generation
                |
                v
          AI Assistant
```

## Project Structure

```text
SkillBridge/
│
├── app/
│   └── main.py
│
├── engine/
│   └── skillbridge_engine.py
│
├── Policy Documents/
│   ├── alert_rules.md
│   ├── attendance_policy.md
│   ├── faq.md
│   ├── grading_policy.md
│   └── progress_milestones.md
│
├── starter_notebook.ipynb
├── .gitignore
└── README.md
```

**Note:** The `Dataset/` and `Query Files/` folders are kept locally and excluded from this repository.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/upadhyaashwinkumar-droid/SkillBridge.git
cd SkillBridge
```

### 2. Create a virtual environment

```bash
py -3.12 -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install streamlit pandas numpy faiss-cpu google-genai openai python-dotenv
```

### 5. Configure API credentials

Configure the key as an environment variable or in Streamlit secrets. The environment
variable takes precedence; when it is unset or blank, SkillBridge falls back to
`.streamlit/secrets.toml`:

```env
GOOGLE_API_KEY=your_google_api_key
```

For Streamlit secrets, add `GOOGLE_API_KEY = "your_google_api_key"` to
`.streamlit/secrets.toml`. Keep API keys private and never commit credentials.

### 6. Add the required data

Place the required CSV files inside the local `Dataset/` folder. These files are intentionally not included in this repository.

### 7. Run the application

```bash
streamlit run app/main.py
```

The dashboard will open in your browser.

Dataset ZIP uploads are limited to 100 MiB of total uncompressed content.

## Academic Analysis

SkillBridge uses structured calculations to analyze student performance and attendance.

The grading formula uses the following assessment weights:

- Quizzes: 20%
- Assignments: 30%
- Projects: 25%
- Exams: 25%

Attendance is calculated using weighted session types, with lab sessions receiving greater weight than regular sessions.

## Retrieval-Augmented Generation

The AI Assistant uses a retrieval-based approach:

1. Policy documents are converted into embeddings.
2. FAISS creates a searchable vector index.
3. Relevant document passages are retrieved for a user's question.
4. The AI model generates an answer grounded in the retrieved information.
5. Source document names are provided alongside answers.

Structured academic queries are handled separately by the deterministic data engine.

## Current Status

- [x] Interactive Streamlit dashboard
- [x] Structured academic data analysis
- [x] Grade and attendance calculations
- [x] Academic alert generation
- [x] FAISS-based policy retrieval
- [x] AI-powered policy question answering
- [x] Basic application testing
- [ ] Public deployment

## Future Improvements

- Student and mentor authentication
- Individual student progress tracking
- Automated academic notifications
- Expanded analytics and visualizations
- Secure cloud deployment

## Author

**Ashwin Upadhya**

GitHub: [@upadhyaashwinkumar-droid](https://github.com/upadhyaashwinkumar-droid)

---

*SkillBridge – Making academic insights more accessible through AI.*
