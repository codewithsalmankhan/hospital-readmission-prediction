"""Build the project update report as PDF and Word from results/baseline.json."""
from pathlib import Path
import json
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

root = Path(__file__).resolve().parents[1]
r = json.loads((root / "results/baseline.json").read_text())
cm = r["confusion_matrix_at_0_5"]
repo_url = "https://github.com/codewithsalmankhan/hospital-readmission-prediction"

# Content blocks: (kind, value). Text uses **bold** markup.
content = [
    ("title", "Project Update: Predicting Hospital Readmission Using Machine Learning"),
    ("p", "Salman Khan | WSU ID: u443p296 | November 17, 2026"),
    ("link", ("GitHub repository: ", repo_url)),
    ("h", "1. Research Objectives"),
    ("p", "**Problem and significance.** Hospital readmissions within 30 days are a big concern because they affect patient outcomes and cost hospitals money. In the US, hospitals with high readmission rates get lower payments under the Hospital Readmissions Reduction Program. If a model can flag high-risk patients before discharge, hospitals could plan better follow-up care for them."),
    ("p", "**Overall goal.** My goal is to predict whether a patient with diabetes will be readmitted within 30 days using the data recorded during their hospital visit, and to see if engineered features do better than the raw fields."),
    ("p", "**Specific objectives.**"),
    ("ol", [
        "Build a baseline model on the raw encounter fields, keeping each patient in either the training or the test data, not both.",
        "Create new features from the diagnosis codes, medications and prior visits (diagnosis groups and comorbidity flags), and compare them with the raw fields using logistic regression, random forest, SVM and gradient boosting.",
        "Check how well the models rank patients, how well their probabilities are calibrated, and which threshold makes sense for discharge planning.",
    ]),
    ("p", "**Expected contributions.** A fair comparison of raw and engineered features on a public dataset, with code that anyone can rerun. Published work on this dataset usually reports ROC-AUC in the mid-0.60s, so I want to see whether feature engineering can improve on that."),
    ("h", "2. Materials and Methods"),
    ("h2", "2.1 Dataset"),
    ("p", "**Name and source.** Diabetes 130-US Hospitals for Years 1999–2008 from the UCI Machine Learning Repository (Clore et al., 2014). It is public and de-identified."),
    ("p", f"**Description.** The data has {r['encounters']:,} encounters from {r['patients']:,} patients across 130 US hospitals. It includes demographics, admission details, diagnosis codes, medications, lab results and prior visit counts. I made the target binary: readmitted within 30 days (&lt;30) is 1, and readmitted after 30 days or not readmitted is 0. There are {r['target_counts']['<30']:,} positive encounters ({r['target_counts']['<30'] / r['encounters']:.2%})."),
    ("p", f"**Partitioning.** Many patients have more than one encounter, so I split by patient instead of by row. I used GroupShuffleSplit with 20% of patients in the holdout (random_state = 42). This gave {r['train_encounters']:,} training and {r['test_encounters']:,} holdout encounters, with no patient in both. The holdout positive rate is {r['test_positive_rate']:.2%}. For the final project I will set aside a new test set and use 5-fold grouped cross-validation. I have already looked at this holdout, so I will not use it as the final test."),
    ("h2", "2.2 Data Preprocessing"),
    ("p", f"I treated the “?” values as missing. For numeric columns I filled missing values with the median and standardized them. For categorical columns I used one-hot encoding with a “Missing” category. Both steps were fitted on the training data only. I dropped weight because {r['missing_percent']['weight']}% of it is missing. A1Cresult and max_glu_serum are mostly empty because the test was not done, so I need to handle them carefully instead of treating them as normal missing values."),
    ("p", "**Class imbalance.** Only about 11% of encounters are positive. I did not use class weights or resampling in the baseline, and this is the main reason recall is so low at the 0.5 threshold. I will try class weights and threshold tuning next."),
    ("p", "**Cohort.** 2,423 encounters ended with the patient dying or going to hospice (discharge codes 11, 13, 14 and 19–21). These patients mostly can't be readmitted, but right now they are counted as negatives. I will look into this in the cohort audit."),
    ("h2", "2.3 Feature Extraction and Selection"),
    ("p", "**Input features (baseline).** The baseline uses 14 raw fields: race, gender, age group, admission type, time in hospital, number of lab procedures, number of procedures, number of medications, outpatient, emergency and inpatient visits in the year before, number of diagnoses, medication change, and whether diabetes medication was prescribed."),
    ("p", "**Feature extraction (planned).** ICD-9 diagnosis groups, comorbidity flags based on those groups, total prior visits, and number of medication changes. I have not built these yet."),
    ("p", "**Selection and representation.** I have not done feature selection yet. The model input is the scaled numeric features plus the one-hot encoded categorical features. I also need to check that each feature is known at discharge, so the model does not use information it would not have in practice (leakage)."),
    ("h2", "2.4 Proposed Models and Methodology"),
    ("p", "**Baseline model.** Logistic regression with scikit-learn defaults (L2 penalty, C = 1.0, lbfgs solver), max_iter = 1000 and no class weights."),
    ("p", "**Proposed models.** Logistic regression, random forest, SVM (if it is not too slow on this many rows) and gradient boosting, each trained once on the raw features and once on the engineered features."),
    ("p", "**Training strategy.** I will tune hyperparameters with 5-fold grouped cross-validation and use the final test set only once at the end."),
    ("p", "**Evaluation metrics.** ROC-AUC and average precision are the main metrics because the classes are imbalanced. I will also report precision, recall, F1-score, confusion matrices and calibration."),
    ("h", "3. Primary Results (Preliminary)"),
    ("p", "These are the results of my first logistic regression on the holdout. They come from one split only, so they are preliminary, and they do not compare engineered features yet."),
    ("table", [
        ["Metric", "Holdout result"],
        ["ROC-AUC", f"{r['roc_auc']:.3f}"],
        ["Average precision", f"{r['average_precision']:.3f}"],
        ["Positive rate (holdout)", f"{r['test_positive_rate']:.3f}"],
        ["Precision at 0.5", f"{r['precision_at_0_5']:.3f}"],
        ["Recall at 0.5", f"{r['recall_at_0_5']:.3f}"],
        ["Confusion matrix (TN, FP; FN, TP)", f"{cm[0][0]:,}, {cm[0][1]:,}; {cm[1][0]:,}, {cm[1][1]:,}"],
    ]),
    ("p", f"At the 0.5 threshold the model only caught {cm[1][1]} of the {cm[1][0] + cm[1][1]:,} readmitted encounters. I have not tested **statistical significance** yet because there is only one model and one split. In the final report I will give the mean and standard deviation across the cross-validation folds and compare the feature sets fold by fold."),
    ("h", "4. Discussion"),
    ("p", f"The ROC-AUC of {r['roc_auc']:.3f} shows the model ranks patients somewhat better than chance, which is close to what other papers report for this dataset. Average precision ({r['average_precision']:.3f}) is higher than the positive rate ({r['test_positive_rate']:.3f}), which also shows some signal. But at the default 0.5 threshold the model finds less than 1% of readmissions, because with only about 11% positives very few predicted probabilities go above 0.5. I need to pick a better threshold, try class weights and check calibration on validation data."),
    ("p", "There are also some limitations. The data is old (1999–2008), some important variables are not recorded, many patients appear more than once, and I only used one random split. Readmissions to a different hospital may not be in the data. I also still need to check for leakage and decide how to handle patients who died or went to hospice."),
    ("h", "5. Conclusion"),
    ("p", f"So far I have gone from the proposal to exploring the dataset and building a baseline that can be rerun, with a ROC-AUC of {r['roc_auc']:.3f}. I have not answered my main question yet, whether engineered features help, and I have not compared the baseline with any other model. That is the main work for next week. If engineered features do help, it would show that the data hospitals already collect can be used better to find patients at risk of being readmitted."),
    ("h", "6. Current Status and Next Steps"),
    ("p", "**Current status:** model development. Preprocessing and the first baseline are done."),
    ("p", "**Completed milestones:** project proposal; downloading the dataset; checking missing values and the target; the patient-separated baseline and evaluation code; a public GitHub repository with the code, results and README."),
    ("p", "**Ongoing activities:** checking which encounters to include and which features are available at discharge, including leakage checks."),
    ("p", "**Expected deliverables:** the final report, and the GitHub repository with code and results that can be rerun."),
    ("p", "**Next milestones:**"),
    ("ul", [
        "November 19: finish the cohort and leakage check, set aside the final test set, and set up grouped cross-validation.",
        "November 21: build the engineered features, then train and compare all models on the raw and engineered features.",
        "November 23: choose thresholds, check calibration, and evaluate the final models once on the test set.",
        "Final submission (next week): final report with results and limitations, and the updated repository.",
    ]),
    ("h", "Reference"),
    ("p", "Clore, J., Cios, K., DeShazo, J., &amp; Strack, B. (2014). Diabetes 130-US hospitals for years 1999–2008 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J"),
]


def to_rl(text):
    # Convert **bold** markup to reportlab tags
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def build_pdf(path):
    # Render the content blocks with reportlab
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    story = []
    for kind, value in content:
        if kind == "title":
            story.append(Paragraph(value, styles["Title"]))
        elif kind == "h":
            story.append(Paragraph(value, styles["Heading2"]))
        elif kind == "h2":
            story.append(Paragraph(value, styles["Heading3"]))
        elif kind == "p":
            story.append(Paragraph(to_rl(value), body))
            story.append(Spacer(1, 5))
        elif kind == "link":
            story.append(Paragraph(f'<b>{value[0]}</b><link href="{value[1]}" color="blue">{value[1]}</link>', body))
            story.append(Spacer(1, 5))
        elif kind in ("ol", "ul"):
            items = [ListItem(Paragraph(to_rl(item), body), leftIndent=18) for item in value]
            if kind == "ol":
                story.append(ListFlowable(items, bulletType="1", bulletFormat="%s.", leftIndent=18, bulletFontSize=10))
            else:
                story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=18, bulletFontSize=9))
            story.append(Spacer(1, 5))
        elif kind == "table":
            table = Table(value, colWidths=[3.3 * inch, 2.6 * inch], repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(table)
            story.append(Spacer(1, 8))
    SimpleDocTemplate(str(path), pagesize=(612, 792), rightMargin=54, leftMargin=54, topMargin=48, bottomMargin=48, title="Project Update: Predicting Hospital Readmission", author="Salman Khan").build(story)


def add_runs(paragraph, text):
    # Add text to a Word paragraph, bolding **marked** parts
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            paragraph.add_run(part).bold = i % 2 == 1


def add_hyperlink(paragraph, url):
    # Word has no high-level hyperlink API, so build the XML element
    rel_id = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(color)
    props.append(underline)
    run.append(props)
    text = OxmlElement("w:t")
    text.text = url
    run.append(text)
    link.append(run)
    paragraph._p.append(link)


def build_docx(path):
    # Render the content blocks with python-docx
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = Inches(0.75)
    section.top_margin = section.bottom_margin = Inches(0.67)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    for name in ("Title", "Heading 1", "Heading 2"):
        doc.styles[name].font.color.rgb = RGBColor(0, 0, 0)
    doc.styles["Title"].font.size = Pt(20)
    doc.core_properties.title = "Project Update: Predicting Hospital Readmission"
    doc.core_properties.author = "Salman Khan"
    for kind, value in content:
        if kind == "title":
            doc.add_heading(value, level=0)
        elif kind == "h":
            doc.add_heading(value, level=1)
        elif kind == "h2":
            doc.add_heading(value, level=2)
        elif kind == "p":
            add_runs(doc.add_paragraph(), value)
        elif kind == "link":
            paragraph = doc.add_paragraph()
            paragraph.add_run(value[0]).bold = True
            add_hyperlink(paragraph, value[1])
        elif kind in ("ol", "ul"):
            style = "List Number" if kind == "ol" else "List Bullet"
            for item in value:
                add_runs(doc.add_paragraph(style=style), item)
        elif kind == "table":
            table = doc.add_table(rows=len(value), cols=2, style="Table Grid")
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for row, cells in zip(table.rows, value):
                row.cells[0].width, row.cells[1].width = Inches(3.3), Inches(2.6)
                for cell, text in zip(row.cells, cells):
                    cell.text = text
            for cell in table.rows[0].cells:
                cell.paragraphs[0].runs[0].bold = True
                shading = OxmlElement("w:shd")
                shading.set(qn("w:val"), "clear")
                shading.set(qn("w:fill"), "D9D9D9")
                cell._tc.get_or_add_tcPr().append(shading)
            doc.add_paragraph()
    doc.save(path)


build_pdf(root / "Project_Update_Report.pdf")
build_docx(root / "Project_Update_Report.docx")
print("Wrote Project_Update_Report.pdf and Project_Update_Report.docx")
