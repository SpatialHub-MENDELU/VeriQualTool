# Interview Dataset: Adoption and Implementation of Artificial Intelligence in Slovak Enterprises, Bilingual Qualitative Dataset (Two Waves)

## Summary
This dataset contains anonymized transcripts of semi-structured interviews on the adoption and
implementation of Artificial Intelligence (AI) in Slovak organizations, collected in two waves
within the **AI-ImpactSK** project (Faculty of Business Management, Bratislava University of Economics and Business). It comprises **58 interviews** (Wave 1 = 29, Wave 2 = 29) with owners, executives, managers and specialists across micro-to-large enterprises and public institutions. Each interview
is provided as a verbatim and a cleaned transcript (both also in English translation), together with an anonymized participant metadata table, a structured thematic codebook, and a segment-level thematic coding file. Audio recordings are not shared (voice is identifying; consent covered transcription and analysis only).

## Dataset at a glance
- Interviews: 58 (Wave 1 = 29, Wave 2 = 29)
- Verbatim transcripts: 58 Slovak + 58 English translations
- Cleaned transcripts: 58 Slovak + 58 English translations
- Transcript files in total: 232 (.txt, UTF-8)
- Participant metadata: 58 rows × 15 variables
- Thematic coding: 629 coded segments; codebook with 24 themes in 8 categories
- Formats: .txt (UTF-8) transcripts; .csv metadata & coding; .xlsx codebook; .json machine-readable codebook; .docx protocol
- Language: Slovak originals with English translations for all transcripts; documentation in English
- License: CC BY 4.0

## Repository structure
```
DATASET_PUBLIC/
  README.md                     - this file
  participants_metadata.csv     - one row per interview (anonymized, English)
  codebook.xlsx                 - thematic codebook (24 themes: definitions, criteria, quotes, frequencies)
  codebook.json                 - machine-readable codebook + controlled vocabularies (JSON)
  thematic_coding.csv           - segment-level thematic coding (629 segments, anonymized)
  fieldwork_report.xlsx         - recruitment & response figures (Wave 1 actual; Wave 2 full-wave agency report)
  interview_protocol_EN.docx    - interview protocol (English translation)
  interview_protocol_SK.docx    - interview protocol (Slovak original)
  transcripts_verbatim/         - 58 Slovak verbatim transcripts + 58 English translations (_EN): F1_NN_verbatim.txt / F1_NN_verbatim_EN.txt
  transcripts_clean/            - 58 Slovak cleaned transcripts + 58 English translations (_EN): F1_NN_clean.txt / F1_NN_clean_EN.txt
  figures/                      - dataset composition & theme-coverage charts (PNG)
  MANIFEST.txt                  - file inventory
  checksums.txt                 - SHA-256 checksums
```

## Identifiers and file naming
Each interview has a stable ID: **F1.NN** (Wave 1) or **F2.NN** (Wave 2). File names use the form
`F1_NN` / `F2_NN`. The same ID links a verbatim transcript, its cleaned Slovak and English versions,
the metadata row, and all thematic-coding rows. Files use ASCII names, UTF-8 encoding.

**Note on one interview (two companies).** In one Wave-2 interview, the respondent was managing
director of two companies and answered for both within a single call. Several answers could not be
attributed to one company specifically. In the source transcription this was initially prepared as
two company-specific cleaned transcripts; in the published dataset it is provided as a single
combined cleaned transcript (F2.02) that covers both companies, accompanied by one shared verbatim
transcript. This is reported here as a transparent data-curation decision (part of data cleaning),
not a data error.

**Note on one excluded Wave-1 interview (cross-wave duplicate).** The market-research agency reported
30 completed Wave-1 interviews, whereas this dataset lists 29 Wave-1 transcripts. One Wave-1 respondent
also participated in Wave 2; the Wave-1 interview with this respondent was excluded from the dataset to
avoid duplication, leaving 29 Wave-1 transcripts. Full call dispositions and completion counts for both
waves are reported in fieldwork_report.xlsx.

## Data dictionary

### participants_metadata.csv (one row per interview)
| Variable | Description |
|---|---|
| participant_id | Interview ID (F1.NN / F2.NN) |
| wave | Data-collection wave (1 / 2) |
| sector | Industry / sector |
| company_size | micro (<10) / small (10-49) / medium (50-249) / large (250+) / unknown |
| respondent_type | management / IT-technical team / marketing-sales / specialist / founder-owner / HR-administration / other |
| respondent_role | Position / role (personal name removed) |
| ai_use_area | Area / process where AI is used |
| ai_type | Type(s) of AI (generative AI, predictive analytics, AI agents, NLP/OCR, computer vision, proprietary AI product, open-source) |
| involvement_level | directly implemented / project manager / closely informed / user / unclear |
| interview_language | Language of the interview (Slovak) |
| verbatim_file | Linked verbatim transcript (Slovak) |
| verbatim_file_en | Linked verbatim transcript (English translation) |
| clean_file | Linked cleaned transcript (Slovak) |
| clean_file_en | Linked cleaned transcript (English translation) |
| notes | Remarks (e.g., size inferred at organization level; repeat participant) |

Wave 1 `company_size` values flagged in `notes` as "size from organization (not stated in interview)"
were assigned from the (known) organization; "unknown" = not stated by the respondent.

### thematic_coding.csv (one row per coded segment)
| Variable | Description |
|---|---|
| wave | Data-collection wave (1 / 2) |
| participant_id | Interview ID |
| category | Codebook category (A–H) |
| category_name | Category label |
| theme_code | Theme code (e.g., A2, E1) |
| theme | Theme label (English) |
| subtheme | Short sub-theme label (Slovak) |
| paraphrase | Short paraphrase of the coded statement (Slovak) |
| quote | Verbatim quote from the anonymized transcript (Slovak; may contain placeholders) |
| intensity | Salience of the theme in the segment (low / medium / high) |

### codebook.xlsx
Three sheets: **Codebook** (24 themes with category, operational definition, inclusion and exclusion
criteria, an illustrative English quote, and frequency), **Theme frequency** (themes ranked by
coverage), and **About** (method and notes).

## Transcript format and bilingual structure
Each transcript opens with a short standardized header (ID, wave, transcript type, anonymization note)
followed by the dialogue. Two versions are provided: **verbatim** (near-literal) and **cleaned**
(light editing; fillers and repetitions removed, meaning preserved). **Both** versions are provided
in Slovak and English with the same ID: `..._verbatim.txt` / `..._verbatim_EN.txt` and
`..._clean.txt` / `..._clean_EN.txt` (232 transcript files in total). English translations are
AI-assisted and reviewed by the authors.

Speaker labeling is consistent across transcript types. Both **cleaned** and **verbatim** transcripts
use role labels (`Anketár:` / `Interviewer:` and `Respondent:`); the original transcription source
labels (e.g., `Rečník 1`/`Rečník 2`) were normalized to these role labels during preparation. 

## Anonymization
Direct identifiers were replaced with neutral placeholders. Slovak files use `[RESPONDENT]`,
`[OSOBA]` (any other named individual), `[SPOLOČNOSŤ]`, `[ANKETÁR]`, `[EMAIL]`; English files use
`[RESPONDENT]`, `[PERSON]`, `[COMPANY]`, `[INTERVIEWER]`, `[EMAIL]`. Names of third-party tools and
public brands (e.g., AI tools) were retained for analytic value.

Anonymization was applied across transcripts, metadata, the codebook and the coding file, including
cross-references to other participants, names spoken in greetings, the interviewers' names, and
e-mail addresses (including phonetically dictated ones). After preparation, the full corpus (all 232
transcript files plus the metadata, codebook and coding tables) was independently re-scanned; no
personal names, interviewer names or e-mail addresses remain. Audio recordings are not shared.

## Thematic analysis
The dataset includes a framework-based thematic analysis (Braun & Clarke): familiarization, open
coding, category/theme building, review, and assessment of saturation. The unified codebook has
**8 categories and 24 themes**, applied across all 58 interviews (629 coded segments).
Coverage = the number of interviews in which a theme appears at least once, divided by 58.

### Table 2. Theme frequencies across 58 interviews
| Theme | Category | Interviews (n) | Coverage (%) |
|---|---|---|---|
| Application areas & processes | Use areas & data | 49 | 84% |
| Future plans & expansion | Future | 48 | 83% |
| AI technologies used | Technology & sourcing | 46 | 79% |
| Approach & phases | Implementation process | 41 | 71% |
| Motivation | Context & motivation | 39 | 67% |
| Benefits | Results & practices | 39 | 67% |
| Trigger & initiator | Context & motivation | 33 | 57% |
| Goals | Context & motivation | 31 | 53% |
| Teams & responsibilities | Implementation process | 30 | 52% |
| Data & data security | Use areas & data | 29 | 50% |
| Build / buy / adapt | Technology & sourcing | 28 | 48% |
| Employee adoption & resistance | Challenges | 28 | 48% |
| Technical challenges | Challenges | 24 | 41% |
| Best practices | Results & practices | 23 | 40% |
| Barriers (general) | Challenges | 20 | 34% |
| Legal & ethical challenges | Challenges | 16 | 28% |
| Profile of use | Use areas & data | 13 | 22% |
| Success measurement & KPIs | Results & practices | 13 | 22% |
| Organizational challenges | Challenges | 10 | 17% |
| Governance | Governance & regulation | 8 | 14% |
| Testing | Implementation process | 5 | 9% |
| Selection criteria & supplier | Technology & sourcing | 4 | 7% |
| Regulation | Governance & regulation | 4 | 7% |
| Licensing & open-source | Technology & sourcing | 2 | 3% |

## Table 1. Dataset construction stages

| Stage | Timeline | Actors & tools | Method & details |
|---|---|---|---|
| Data collection | Wave 1: 28 Aug–9 Oct 2025; Wave 2: 10 Apr–2 Jun 2026 | Market-research agency (CATI) | Semi-structured telephone interviews (~20 min); structured guide (blocks A–F); audio-recorded with consent; Wave 1: 135 dialled, 81 connected, 30 completed; Wave 2: 435 dialled, 377 connected, 29 completed interviews per agency report; dataset has 29 transcripts (one call covered two companies, provided as a single combined transcript, F2.02) — see fieldwork_report.xlsx |
| Transcription | 2025–2026 | Research team (AI-assisted) | Verbatim + cleaned (fillers/repetitions removed; meaning preserved) |
| Anonymization | 2026 | Research team | Direct identifiers → neutral placeholders across all files; audio not shared |
| Translation | 2026 | Research team (AI-assisted; authors provide final review/approval) | Verbatim + cleaned transcripts + protocol translated SK→EN; Slovak = source of record |
| Coding | 2026 | Research team (AI-assisted) | Framework thematic analysis; 8 categories, 24 themes; 629 segments; codebook with definitions/criteria/quotes/frequencies |

**Note on lettering.** The interview guide's blocks (A–F, `interview_protocol_EN.docx` / `interview_protocol_SK.docx`)
and the codebook's categories (A–H, `codebook.json` / `codebook.xlsx`) are two distinct schemes that happen to
both use letters starting at A; their content does not align one-to-one (e.g., guide block B "Areas of use and
technology selection" spans codebook categories B "Use areas & data" and C "Technology & sourcing"). Use
`theme_code` (e.g., A2, E1) — not the guide's block letters — to refer to codebook categories/themes.

## Ethics statement
Participation was voluntary and audio-recorded with informed consent for transcription, analysis and
publication of anonymized outputs. The study received approval from the institutional ethics committee
of the Bratislava University of Economics and Business (Reference: EKEUBA 5/2025; date of approval: 27 April 2025). Consent was obtained verbally and recorded on the audio file (telephone interviews); written consent was not collected. Processing
complies with the GDPR; only anonymized data are shared, and audio recordings are not published.
No personal names, company names or sensitive identifiers are retained in the shared files.

## Limitations
- Transcripts are based on audio that is not shared; cleaned transcripts involved light LLM-assisted editing, which may smooth disfluencies and nuance.
- Both waves were recruited via a market-research agency (CATI); sampling is purposive/convenience, not statistically representative.
- English translations were produced with LLM assistance; the Slovak originals are the source of record and a bilingual the authors provide the final review and approval before citing English quotations.
- Some company-size values for Wave 1 are organization-level estimates rather than respondent-stated figures (flagged in metadata).
- Thematic coding is a first pass produced with AI assistance; the authors provide the final review and approval.
- The dataset is context-specific to Slovakia and should be generalized with care.

## Value of the data (reuse potential)
- A reusable bilingual (Slovak/English) interview corpus on enterprise AI adoption in a Central-European SME-heavy economy.
- A structured codebook and segment-level coding enabling secondary thematic analysis, comparative and cross-country research, and qualitative-methods training.
- Rich metadata (sector, size, role, AI type, involvement) supporting cross-sectional comparison.
- Suitable for NLP/ML reuse (e.g., training or benchmarking models for thematic classification, sentiment analysis or information extraction), supported by the bilingual transcripts and segment-level coding.

## Funding
This work was supported by the European Union – NextGenerationEU through the Recovery and Resilience Plan for Slovakia under project No. 09I05-03-V02-00003/2025/VA (AI-ImpactSK); 100% share.

## License
Creative Commons Attribution 4.0 International (CC BY 4.0).

## Versioning
Version 1.0. DOI: 10.5281/zenodo.21891565. Release date, version history and any subsequent
updates are recorded on the Zenodo record page itself (see the "How to cite" link below).

## How to cite
Štetka, P., Grisáková, N., Baziuk, A. (2026). Interview Dataset: Adoption and Implementation of Artificial
Intelligence in Slovak Enterprises, Bilingual Qualitative Dataset (Two Waves) [Data set]. Zenodo.
DOI: 10.5281/zenodo.21891565. https://doi.org/10.5281/zenodo.21891565

## Contact
Andriana Baziuk (corresponding author) — andriana.baziuk@euba.sk
Peter Štetka — peter.stetka@euba.sk
Nora Grisáková — nora.grisakova@euba.sk
Faculty of Business Management, Bratislava University of Economics and Business, Dolnozemská cesta 1, 852 35 Bratislava, Slovakia
