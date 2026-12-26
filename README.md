# AI Note Summarizer

## Project Description
AI Note Summarizer is a Python-based application that uses Artificial Intelligence to summarize documents and extract important key points.

The application provides a simple interface using Streamlit.

## Technologies Used
- Python
- Streamlit
- Hugging Face Transformers
- BART Summarization Model
- SQLite Database
- Scikit-learn
- PyMuPDF
- Python-docx

## Main Features
- User registration and login
- Upload PDF, DOCX and TXT documents
- Extract and clean document text
- Generate AI-based summaries
- Choose summary length
- Extract important key points
- Save summaries in a database
- Download summaries in PDF, DOCX and TXT formats

## Dataset
The project uses the SciTLDR-A dataset for dataset inspection and reference-summary examples.

- Total records: 3,229
- Training records: 1,992
- Validation records: 619
- Testing records: 618

The dataset contains original text (`source`) and reference summaries (`target`).

The BART model is pretrained and has not been fine-tuned on this dataset.

## Project Files
- `AI_note_summarizer_final.ipynb` – Main project notebook.
- `app.py` – Streamlit application.
- `style.css` – Application styling.

## Limitations
- Large documents may take longer to process.
- Scanned PDFs are not supported because OCR is not implemented.
- AI-generated summaries may contain incomplete or inaccurate information.
- Users should verify summaries against the original documents.

## How to Run
The notebook contains the project setup and execution instructions.

## Project Purpose
This project is developed as an academic project to demonstrate AI-based document summarization, text processing, database management and web application development.
