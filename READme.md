This is an  AI-Powered Multi-Disciplinary Resume Screener

 Project Overview
Developed as part of an minor project  technical assessment, this system utilizes Natural Language Processing (NLP) and "Machine Learning" to categorize and rank resumes. 

The system can distinguish between "Data Science", "Mechanical Engineering", and "Arts/HR" profiles using "TF-IDF Vectorization" and "Cosine Similarity".

 Key Features:

Vector Space Modeling: Converts unstructured PDF data into mathematical vectors.
Semantic Ranking: Ranks candidates based on job-description relevance.
Hybrid Extraction: Supports both digital text extraction and metadata-aware classification.

Tech Stack:

Language used: IDLE Python 3.13
Libraries Required: Scikit-learn, PyPDF2, NumPy
Algorithm: Cosine Similarity

How to Run the script:

1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Place PDFs in the `/data` folder.
4. Run `python application.py`