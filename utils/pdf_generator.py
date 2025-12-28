from fpdf import FPDF
from datetime import datetime
import os

def clean_text(text):
    """
    Removes/normalizes unicode characters that FPDF (latin-1) cannot handle.
    """
    return (
        text.replace("—", "-")
            .replace("–", "-")
            .replace("’", "'")
            .replace("“", '"')
            .replace("”", '"')
            .replace("…", "...")
    )

def generate_pdf_report(input_df, prediction, probability, output_path="reports/prediction_report.pdf"):
    """
    Generates a safe PDF report without unicode errors (for FPDF).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)

    # Title (cleaned)
    title = clean_text("DiabetoCare - Diabetes Prediction Report")
    pdf.cell(200, 10, txt=title, ln=True, align="C")

    pdf.set_font("Arial", "", 12)
    pdf.ln(10)

    # Date
    pdf.cell(200, 8, txt=f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(5)

    # --- Input Features ---
    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 8, txt="Patient Details:", ln=True)
    pdf.set_font("Arial", "", 12)

    for col in input_df.columns:
        value = clean_text(str(input_df.iloc[0][col]))
        pdf.cell(200, 8, txt=f"{col}: {value}", ln=True)

    pdf.ln(5)

    # --- Prediction ---
    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 8, txt="Prediction Result:", ln=True)

    pdf.set_font("Arial", "", 12)
    label = "Diabetic" if prediction == 1 or prediction == "Diabetic" else "Non-Diabetic"
    pdf.cell(200, 8, txt=f"Prediction: {label}", ln=True)
    pdf.cell(200, 8, txt=f"Probability of Diabetes: {float(probability):.3f}", ln=True)

    # --- Save PDF ---
    pdf.output(output_path)
    return output_path