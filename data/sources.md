# InterviewForge AI — Verified Dataset Sources & Licensing Audit

All raw datasets in `data/raw/` were verified for permissive open-source licensing, absence of personal or proprietary candidate data, and legal redistribution before collection.

**Collection Date:** `2026-12-07`  
**Licensing Audit Date:** `2026-12-07`

---

## Downloaded & Verified Sources

### 1. CodePrep Open Interview Questions
- **Local File:** `data/raw/codeprep_questions.json`
- **Repository:** https://github.com/codeprepdev/codeprep-questions
- **Download URL:** https://raw.githubusercontent.com/codeprepdev/codeprep-questions/main/data/questions.json
- **Format:** JSON (`110` records, `139,141` bytes)
- **License:** `CC-BY-4.0` (Creative Commons Attribution 4.0 International — verified in `LICENSE` and `questions.json` metadata)
- **Redistribution:** Permitted with attribution and indication of modifications.
- **Attribution & Modifications:** Credit `CodePrep — https://codeprep.dev`. Derived records normalize difficulty (`1–5` → `easy/medium/hard`), flatten polymorphic `answer` objects, and canonicalize `skill` identifiers.
- **Technical Domains Covered:** Python, Databases & SQL, HTTP APIs, System Design, AI Engineering, JavaScript, TypeScript, React, Node.js, CSS, Web Platform.

### 2. 30 Seconds of Interviews
- **Local File:** `data/raw/30_seconds_of_interviews.json`
- **Repository:** https://github.com/Chalarangelo/30-seconds-of-interviews
- **Download URL:** https://raw.githubusercontent.com/Chalarangelo/30-seconds-of-interviews/master/data/questions.json
- **Format:** JSON (`103` records, `159,764` bytes)
- **License:** `MIT` License (verified at repository root)
- **Redistribution:** Permitted with preservation of the MIT copyright and permission notice.
- **Technical Domains Covered:** Full Stack / Web (JavaScript, React, HTML, CSS, Node.js, Accessibility, Security).

### 3. Data Science Interviews
- **Local Files:**
  - `data/raw/ds_interviews_technical.md` (`25,720` bytes)
  - `data/raw/ds_interviews_theory.md` (`81,344` bytes)
- **Repository:** https://github.com/alexeygrigorev/data-science-interviews
- **Download URLs:**
  - https://raw.githubusercontent.com/alexeygrigorev/data-science-interviews/master/technical.md
  - https://raw.githubusercontent.com/alexeygrigorev/data-science-interviews/master/theory.md
- **Format:** Markdown Q&A (`11` technical items + `166` theory items parsed)
- **License:** `CC-BY-4.0` (Creative Commons Attribution 4.0 International — verified at repository root)
- **Redistribution:** Permitted with attribution and indication of modifications.
- **Attribution & Modifications:** Credit Alexey Grigorev & contributors (`https://github.com/alexeygrigorev/data-science-interviews`). Derived records parse Markdown sections, map emoji difficulty markers (`👶/⭐/🚀`), normalize Unicode/whitespace, and canonicalize `skill` identifiers. Note: Community answers carry a repository disclaimer and require human review before production use.

### 4. Awesome Generative AI Guide (Interview Prep)
- **Local File:** `data/raw/awesome_genai_60_questions.md` (`97,610` bytes)
- **Repository:** https://github.com/aishwaryanr/awesome-generative-ai-guide
- **Download URL:** https://raw.githubusercontent.com/aishwaryanr/awesome-generative-ai-guide/main/interview_prep/60_gen_ai_questions.md
- **Format:** Markdown Q&A (`52` numbered items parsed)
- **License:** `MIT` License (verified in `LICENSE.md` at repository root)
- **Redistribution:** Permitted with MIT notice preservation.
- **Licensing Caveat:** Some answers reference external third-party blog/figure URLs (`medium.com`, `towardsdatascience.com`, GitHub `img/`). External images are **not** downloaded or redistributed in this repository; only text Q&A content covered by the repository MIT license is processed.

---

## Documentation-Grounded Additions (`requires_human_review: true`)

To fill domain coverage gaps absent from the open-source datasets (`rag_vector_db`, `langchain_langgraph_mcp`, `rest_apis_fastapi`, `java_oop`, `spring_boot`, `git_docker_deployment`, `dsa`), `20` original questions were authored from official technical documentation:
- **pgvector:** https://github.com/pgvector/pgvector
- **LangChain & LangGraph:** https://python.langchain.com/docs/ & https://langchain-ai.github.io/langgraph/
- **Model Context Protocol (MCP):** https://modelcontextprotocol.io/introduction
- **FastAPI & Pydantic:** https://fastapi.tiangolo.com/ & https://docs.pydantic.dev/
- **Oracle Java SE & Spring Framework:** https://docs.oracle.com/javase/tutorial/ & https://docs.spring.io/spring-framework/reference/
- **Docker & Git:** https://docs.docker.com/build/building/multi-stage/ & https://git-scm.com/docs/git-rebase
- **Python Standard Library Docs:** https://docs.python.org/3/library/

---

## Evaluated But Not Downloaded

- **Tech Interview Handbook** (`https://github.com/yangshun/tech-interview-handbook`, `MIT`): Docusaurus web app / handbook rather than a standalone Q&A dataset.
- **Hugging Face Candidate Datasets** (`Aiman1234/Interview-questions`, `ali-alkhars/interviews`, `K-areem/AI-Interview-Questions`): Excluded due to missing explicit license metadata (`license:*` tag absent).
