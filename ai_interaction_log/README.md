# AI Interaction Log & Disclosure

In accordance with the assessment rules requiring full disclosure of AI-assisted development:

## AI Tools & Models Used

1. **Google Antigravity IDE Agent (Gemini 4 Hydrogen / High)**
   - **Used for:** Inspecting the multi-page assessment Google Form, verifying authoritative Indian & WHO mental-health references via web search, architecting the 7-chapter pipeline (`src/sop_pipeline/`), implementing the pure-Python hybrid RAG + sanitizer + Groq/Mock providers + checkpoint/resume orchestrator, writing the 16 automated unit/fault-injection tests, and drafting documentation (`README.md`, `TECHNICAL_DESIGN.md`, `OPERATOR_MANUAL.md`, `DEVELOPER_MANUAL.md`, `FORM_SUBMISSION_GUIDE.md`).
   - **Human / Engineering Verification:** Every module, SHA-256 manifest digest, fault-injection test, CLI workflow (`ingest`, `run`, `generate`, `audit`, `resume`, `repair`, `report`), and word-count limit was executed and verified locally on Python `3.13.1`.

## Exporting Full Transcripts for Form Submission

To attach the complete exported conversation transcript ZIP for Google Form question **13 (`ai_interaction_log/...`)**:
1. Locate this workspace's Antigravity conversation log directory (`transcript.jsonl` / `transcript_full.jsonl`) or export the chat log from your AI IDE/assistant.
2. Place the exported transcript file(s) or `.zip` archive inside `ai_interaction_log/` (e.g., `ai_interaction_log/antigravity_transcript.zip`) before zipping the repository for submission.
3. Reference that path in Form Question 13 (`ai_interaction_log/antigravity_transcript.zip`) and paste any shareable chat links in Form Question 14.
