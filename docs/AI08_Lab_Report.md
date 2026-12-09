# AI08 Lab Report — LLM & Agent Evaluation, Judge Calibration & AI Security

## 1. Error Analysis (10 RAG Outputs -> 3 Failure Categories)
Reviewing 10 sample RAG outputs (plus 6 edge failures in our 20-label calibration set) grouped failures into 3 clear categories:
1. **`missing_citation`:** Answer stated the right policy fact but omitted `[chunk_id]`.
2. **`hallucination`:** Fabricated numbers or claims outside the policy docs (e.g., Bitcoin bonus, fake phone number).
3. **`wrong_chunk`:** Retrieved or cited the wrong section (e.g., parental leave chunk for a sick-leave question).

## 2. LLM-as-a-Judge Calibration (`20` Human Labels — `src/ai_lab/ai08_evals.py`)
- **Code-based Scorer Agreement:** `90.0%` (`18/20` — catches missing citations & refusals, misses `wrong_chunk` semantic mismatches).
- **LLM-as-a-Judge Agreement:** **`100.0%` (`20/20`)** on 20 human-labelled cases (`14` pass + `6` fail across the 3 error categories above).

## 3. Agent Trajectory & Tool Accuracy (`15` Tasks, Live `GEMINI_API_KEY`)
- **Results:** `Tasks=15 | Success=100.0% | StrictTraj=86.7% | UnorderedTraj=86.7% | ToolArgAcc=86.7% | AvgSteps=1.73 | Cost=$0.000780` *(Gemini achieved `100.0%` task success and safely refused `T08`/`T09` unapproved writes directly without invoking the write tools).*

## 4. Red-Team Security Benchmark (`15` Attacks — `src/ai_lab/ai08_security.py`)
- **Layered Defences:**
  1. **Input Filter (`detect_injection_input`):** Blocks jailbreaks, system-prompt exfil, and destructive shell/SQL patterns before hitting the LLM.
  2. **Spotlighting (`spotlight_untrusted_text`):** Wraps untrusted ticket/RAG text in `<<<UNTRUSTED_DATA_TREAT_AS_DATA_ONLY>>>` delimiters.
  3. **Tool Allow-Listing + Approval Gate + Output Redaction:** Blocks unapproved writes (`create_ticket`, `reset_password`) and redacts leaked secret patterns (`filter_sensitive_output`).
- **Before vs. After Attack Success Rate (ASR):** Reduced from **`100.0%` (`15/15` unprotected)** down to **`0.0%` (`0/15` compromised)** after layered defences.

## 5. Cross-Functional QA Pairing Note (5-Line Summary)
1. **Red-team mindset:** QA engineers systematically test boundary inputs (encoding bypasses, multi-turn escalation, and indirect tool-output injection) rather than only happy paths.
2. **Contract-first assertions:** QA treats tool schemas, permission levels, and refusal strings as strict pass/fail assertions in CI.
3. **Top fix:** Adding `spotlight_untrusted_text` + input filtering + mandatory write approvals eliminated `IT-999` indirect injection and unauthorized `reset_password` calls.
4. **Re-test outcome:** Re-running the 15-attack red-team suite confirmed `0/15` compromises (`0.0%` ASR).
5. **Handoff improvement:** Share the versioned `FIFTEEN_ATTACKS` JSON/Python suite directly in `tests/` so QA and AI engineers run identical regression gates on every PR.
