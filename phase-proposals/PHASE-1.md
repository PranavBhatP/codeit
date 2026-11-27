# PHASE-1 — Model Serving & Action Schema

Read this, work through the resources, then write your proposal in a new file
(`phase-proposals/PHASE-1-proposal.md`). Rough is fine; "not sure" is a valid answer and tells
me what to explain.

---

## Goal

**A local model that reliably emits schema-valid actions.**

By the end of this phase, the stub loop's canned steps are replaced by real model output:

- One interface, `complete(messages, schema=None) -> Completion`, with two backends behind it
  (vLLM and Ollama), both reached over OpenAI-compatible HTTP.
- An action schema as Pydantic models: `read_file`, `search`, `edit_file`, `run_command`,
  `done`. One action per turn.
- Generation *constrained* by that schema, so malformed output stops being the common case,
  plus a tolerant text parser as a documented fallback.
- Prompts as versioned template files in `prompts/`, not strings in the loop.
- Every step logged to the trace you built in Phase 0, now with real token counts, raw
  completions and tokens/sec.

**Exit criteria (from the README):** for each of the five action types, the model emits a
schema-valid call that round-trips through the parser, across both backends, logged to a trace.

Nothing in this phase executes an action. The tools are Phase 2. Here the model only *says*
what it would do, and you check that it said it in a valid form.

**Why this phase matters:** how often the model produces a valid action, and which path
(constrained or fallback) produced it, is the first real measurement in the project. Phase 5's
"constrained decoding on vs off" ablation depends on what you record here.

---

## Concepts to understand before proposing

1. **OpenAI-compatible chat API.** The shape of a request (messages, roles, sampling
   parameters) and of a response (choices, finish reason, usage counts). Why this wire protocol
   is a seam rather than a framework.
2. **How a server turns a schema into a constraint.** Constrained decoding masks the model's
   token probabilities at every step so only tokens that keep the output valid can be chosen.
   Know what a grammar/FSM is doing at that point, and what it can and cannot guarantee.
3. **Valid is not correct.** A schema-valid action can still be wrong (a file that doesn't
   exist, a bad argument). Be clear about which failures this phase prevents and which remain.
4. **JSON Schema from Pydantic.** What `model_json_schema()` produces, how a discriminated
   union (one `action` tag selecting among five shapes) appears in it, and which schema features
   constrained decoders do and do not support.
5. **Differences between backends.** vLLM and Ollama both accept a schema but through different
   request fields, with different feature coverage. Version matters: these APIs have been
   changing.
6. **Token accounting.** Where prompt and completion token counts come from (the server's
   `usage` field), and how tokens/sec is derived. Why counting tokens yourself is a different
   and harder problem (it belongs to Phase 3).
7. **Serving on 6GB.** Weights plus KV cache has to fit. What `--max-model-len` and
   `--gpu-memory-utilization` trade off in vLLM, and what Ollama's partial CPU offload does to
   speed. Re-read the README's hardware table.
8. **Versioned prompt templates.** What the eval needs from a prompt version (see AGENTS.md:
   no inline prompt strings, results must be attributable to a prompt version).

---

## Resources

**Wire protocol and clients**
- OpenAI API reference, *Chat Completions*: request and response fields, and the
  `response_format` parameter with `json_schema`.
- `httpx` docs: *Quickstart*, *Timeouts*, and *Exceptions*. Timeouts matter here because a
  7B model with CPU offload is slow, and a hung request should become a trace error, not a
  frozen run.

**Constrained decoding**
- vLLM docs, *Structured Outputs*. **Check the docs for the version you install.** The README
  says "guided JSON", and older vLLM versions used `guided_json`-style parameters. Newer ones
  moved to a `structured_outputs` / `response_format` approach. Your installed version is the
  source of truth.
- Ollama docs and blog post on *Structured Outputs* (the `format` field accepting a JSON
  schema).
- Dong et al., *"XGrammar: Flexible and Efficient Structured Generation Engine for Large
  Language Models"* (2024). The backend the README names. Read the introduction and the
  overview of how grammar masks are computed.
- Willard & Louf, *"Efficient Guided Generation for Large Language Models"* (2023), the
  Outlines paper. Shorter and a gentler introduction to the finite-state idea.

**Schema and validation**
- Pydantic v2 docs: *JSON Schema*, *Unions* (especially *Discriminated Unions*), and
  *Validators*. You already use discriminated unions in `trace.py`, so you have seen one used
  for reading. Here it is used to define what the model may write.

**Serving**
- vLLM docs: *Quickstart*, *OpenAI-Compatible Server*, and the engine arguments reference
  (`--max-model-len`, `--gpu-memory-utilization`, `--quantization`).
- Ollama docs: *API* (`/api/chat` and its OpenAI-compatible endpoint), and the Modelfile
  reference for context length (`num_ctx`).
- Kwon et al., *"Efficient Memory Management for Large Language Model Serving with
  PagedAttention"* (2023). Introduction and the KV-cache section, to see why the README's
  per-token KV numbers matter.
- Model card: Qwen2.5-Coder-3B-Instruct and 7B-Instruct on Hugging Face (context length,
  chat template, any notes on tool or JSON use).

**How agents define actions**
- Yang et al., *"SWE-agent"* (arXiv 2405.15793). Revisit the sections on the action space and
  on how errors are reported to the model. This is the design question behind your five
  actions.
- Anthropic, *"Writing effective tools for agents"* (engineering blog). Interface advice that
  carries over to small local models even though the models differ.
- Aider docs, *Edit formats* (skim). The Phase 2 edit strategies come from here. It's useful
  now to see how another harness thinks about what the model should emit.

---

## Questions for your proposal

Please answer these in your own words.

**Interface**
1. What does a `Completion` contain? Which fields come from the server and which does the
   harness compute? Which of them become `Step` fields in the trace?
2. Do the two backends share one class with a different base URL, or are they separate classes?
   What is actually different between them?
3. What does `complete()` do on a timeout, a connection error, or an HTTP error? Remember
   AGENTS.md on exceptions vs data, and that every loop step is traced.

**Action schema**
4. What fields does each of the five actions need? What would you leave out on purpose? Think
   about what a 3B model can do reliably.
5. How do you represent "one of five actions" so the JSON Schema has a clear shape for the
   decoder? What goes wrong with a schema that is too loose, and with one that is too clever?
6. Does the model get to explain its reasoning before the action? What does it cost in tokens
   (6GB budget), and what might it buy in correctness?

**Constraint and fallback**
7. When constrained decoding is on, can the output still fail to parse? Under what conditions
   (think: output cut off at the token limit, backend differences)?
8. What does the fallback parser accept that the strict parser doesn't? When should it run, and
   when should it give up?
9. How will you record which path produced each action (constrained, fallback, or neither),
   so Phase 5 can count them? Does that need a new trace field, and what does the change to the
   schema cost you?

**Prompts**
10. What is a prompt version? How is a template named, loaded, and recorded in the trace
    header? Where do the files live relative to the installed package (a decision I deferred in
    Phase 0)?

**Serving and verification**
11. Which backend do you bring up first, and why? What will you measure on your own GPU
    (`nvidia-smi`, tokens/sec) before you trust any of the README's numbers?
12. Tests can't depend on a live server. How do you test the parser, the schema, and the
    backend clients without one? Which tests need the `live` marker?

**Scope**
13. What belongs to this phase and what does not? List two things you are tempted to build that
    belong to Phase 2 or later.

---

## Suggested order of work (for your proposal to confirm or change)

Not a design. Just the sequence the exit criteria imply:

1. Get one backend serving the 3B model and call it by hand with `httpx`.
2. Settle the action schema and look at its JSON Schema output.
3. Add schema-constrained calls and see what the raw responses look like.
4. Put both backends behind one interface.
5. Write the fallback parser and the prompt templates.
6. Log real steps into the trace and check the exit criteria.

Before step 1, look at what is installed: `nvidia-smi`, `ollama --version`, and whether vLLM
is installable under Python 3.12 on your CUDA driver. That tells us which backend is the
realistic first target.
