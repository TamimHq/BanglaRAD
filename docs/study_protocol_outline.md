# Study Protocol Outline
## Retrospective Development and Validation of an AI System for Chest X-Ray Report Generation in a Bangladeshi Population

> **Note:** This is a draft outline for the clinical collaborator and the ethics submission. The Principal Investigator (a registered physician) should review and finalise it. Fields marked **[PI to complete]** require clinical/institutional input. Structure follows the general BMRC/NREC proposal format.

---

### 1. Title
Retrospective Development and Validation of an AI System for Chest X-Ray Radiology Report Generation in a Bangladeshi Population.

### 2. Principal Investigator / Co-Investigators
- **Principal Investigator (Clinical Lead):** [PI to complete — name, degrees, designation, department, hospital]
- **Co-Investigator (Technical Lead):** Md Tamim Haque, CSE, North South University.
- **Co-Investigators:** [PI to complete — e.g. radiology consultant, other collaborators]

### 3. Background and Rationale
Automated chest X-ray report generation has advanced rapidly using public datasets from US and European hospitals, but no such system has been developed or validated on a Bangladeshi patient population. Given the national shortage of radiologists and the growing volume of imaging, an AI system that can draft a first-pass report has potential value as a clinical assistant. However, models trained on foreign populations may not transfer reliably to local patients, imaging equipment, or disease prevalence. This study develops such a system on public international data and evaluates it, for the first time, on a de-identified Bangladeshi chest X-ray dataset.

### 4. Objectives
- **Primary:** To evaluate the accuracy of an AI-generated chest X-ray report against the reports written by hospital radiologists, on a de-identified Bangladeshi dataset.
- **Secondary:** To build a small, de-identified benchmark of Bangladeshi chest X-rays and reports for research use, and to quantify the performance gap between international and local data (distribution shift).

### 5. Study Design
Retrospective, observational, single-centre study using **existing, de-identified** imaging records. No prospective patient recruitment, no patient contact, and no alteration to any patient's clinical care.

### 6. Study Population and Sample
- **Source:** Chest X-ray studies already present in the hospital's records/PACS. [PI to complete — date range, e.g. studies from Jan–Dec of a given year]
- **Inclusion:** Adult chest X-ray studies with an associated written radiology report and at least one frontal (PA/AP) view.
- **Exclusion:** Paediatric studies (unless separately justified), studies with no report, images of unusable quality.
- **Sample size:** Pilot target of approximately [PI to complete — e.g. 300–500] studies; used primarily as a validation/test set.

### 7. Data Collection Procedure
1. Eligible studies are identified within the hospital by, or under the supervision of, the Principal Investigator.
2. Each study is assigned a **new random study ID** by hospital staff. A secure ID-mapping key linking the new ID to the original record is created and **retained inside the hospital only**; it never leaves the premises and is not shared with the technical co-investigator.
3. De-identification (Section 8) is completed on hospital premises before any file is transferred.
4. Only fully de-identified images and report text, labelled with the random study ID, are transferred to the co-investigator for analysis.

### 8. De-Identification Procedure (critical)
- **Report text:** remove patient name, hospital ID, referring physician, dates of birth, and any free-text identifiers.
- **Image pixel data:** detect and permanently mask or crop any identifying text burned into the image (patient name/ID often printed in a corner). Verified manually.
- **DICOM metadata:** strip all PHI-bearing header tags (patient name, ID, date of birth, accession number, institution-identifying fields as required).
- No identifiable data is stored on any cloud service or personal device. Analysis is performed only on de-identified data.

### 9. Data Storage, Confidentiality, and Access
- De-identified data stored on [PI to complete — secure hospital-approved storage / encrypted drive].
- The ID-mapping key is stored separately and securely within the hospital, accessible only to authorised hospital personnel.
- Access to de-identified data limited to the named investigators.
- Data used solely for this academic study; not sold or shared beyond the named collaboration.

### 10. Ethical Considerations
- **Consent waiver:** As a retrospective study of existing, fully de-identified records with no patient contact and negligible risk, a waiver of individual informed consent is requested, consistent with common practice for de-identified retrospective research. [PI/NREC to confirm.]
- **Risk to participants:** Minimal. No intervention; no change to care. The principal risk is loss of confidentiality, mitigated by the de-identification and storage procedures above.
- **Benefit:** No direct benefit to individual patients; potential future benefit to the population through improved radiology support tools.
- This work will be described as a research prototype only, not a validated diagnostic device.

### 11. Utilisation of Results
Findings will inform the development of locally-validated radiology support tools for Bangladesh and will be disseminated through an academic publication and/or open research benchmark, with de-identified data only.

### 12. Roles and Responsibilities
- **PI (clinical):** oversees record identification, ensures de-identification on premises, guards the mapping key, clinical interpretation, approves publication framing.
- **Co-investigator (technical):** builds and runs the AI system, performs analysis on de-identified data, drafts technical sections and manuscript.

### 13. Timeline (indicative)
- Ethics submission and hospital permission: months 1–3.
- Data identification and de-identification: months 3–4.
- Analysis and evaluation: months 4–6.
- Manuscript preparation: months 6–7.

### 14. Budget
Minimal. No patient costs. Ethics review/processing fee as required by BMRC. Compute costs (cloud GPU) borne by the technical co-investigator. [PI to complete if institutional costs apply.]

### 15. References
[To be completed — Vancouver style, per BMRC requirement. Include key report-generation literature and the public datasets used for development.]
