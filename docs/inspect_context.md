# InspectAI Library Reference

A comprehensive reference for running evaluation tasks with custom scorers, solvers, and datasets using the InspectAI framework.

---

## Table of Contents

1. [Core Module (inspect_ai)](#core-module-inspect_ai)
2. [Solvers (inspect_ai.solver)](#solvers-inspect_aisolver)
3. [Scorers (inspect_ai.scorer)](#scorers-inspect_aiscorer)
4. [Datasets (inspect_ai.dataset)](#datasets-inspect_aidataset)
5. [Tools (inspect_ai.tool)](#tools-inspect_aitool)
6. [Agents (inspect_ai.agent)](#agents-inspect_aiagent)
7. [Models (inspect_ai.model)](#models-inspect_aimodel)
8. [Utilities (inspect_ai.util)](#utilities-inspect_aiutil)
9. [Logging (inspect_ai.log)](#logging-inspect_ailog)
10. [Analysis (inspect_ai.analysis)](#analysis-inspect_aianalysis)
11. [Approval (inspect_ai.approval)](#approval-inspect_aiapproval)
12. [Events (inspect_ai.event)](#events-inspect_aievent)
13. [Hooks (inspect_ai.hooks)](#hooks-inspect_aihooks)

---

## Core Module (inspect_ai)

The core module contains the fundamental building blocks for defining and running evaluations. A **Task** bundles together a dataset, solver pipeline, and scorer to create a complete evaluation. Use `eval()` to run tasks and get back logs with results.

### Task Definition

A Task is the central unit of evaluation—it defines what questions to ask (dataset), how the model should respond (solver), and how to grade responses (scorer). Create a Task when you want to evaluate model capabilities on a specific benchmark or test set.

```python
Task(
    dataset: Dataset | Sequence[Sample],  # Dataset or sample sequence
    setup: Solver | list[Solver] = None,  # Setup solver(s)
    solver: Solver | list[Solver] = generate(),  # Main solver(s)
    scorer: Scorer | list[Scorer] = None,  # Evaluation scorer(s)
    model: str | Model = None,  # Default model
    sandbox: str | tuple[str, str] = None,  # Sandbox environment
    epochs: int | Epochs = None,  # Repetition count
    fail_on_error: bool | float | int = None,  # Error handling
    message_limit: int = None,  # Max messages
    token_limit: int = None,  # Max tokens
    time_limit: int = None,  # Max time in seconds
)
```

### @task Decorator

The `@task` decorator registers a function as an evaluation task, making it discoverable by the CLI (`inspect eval`). Use this when you want to run evaluations from the command line rather than programmatically.

```python
@task
def my_task() -> Task:
    return Task(
        dataset=my_dataset,
        solver=my_solver,
        scorer=my_scorer,
    )
```

### Evaluation Functions

These functions execute evaluations and manage their lifecycle. Use `eval()` for standard runs, `eval_retry()` to resume failed evaluations, `eval_set()` for batch processing with automatic retries, and `score()` to apply new scorers to existing logs without re-running the model.

```python
# Run evaluation
eval(
    tasks: Task | list[Task],  # Task(s) to evaluate
    model: str | Model = None,  # Model(s) for evaluation
    solver: Solver = None,  # Alternative solver
    limit: int = None,  # Sample limit
    epochs: int | Epochs = None,  # Repeat samples
    fail_on_error: bool | float | int = None,  # Failure conditions
    log_dir: str = None,  # Output logging path
    score: bool = True,  # Enable scoring
) -> list[EvalLog]

# Retry failed evaluations
eval_retry(
    tasks: str | list[str],  # Log files for tasks to retry
    max_retries: int = None,
    timeout: int = None,
    score: bool = True,
) -> list[EvalLog]

# Evaluate a collection with retry handling
eval_set(
    tasks: Task | list[Task],
    log_dir: str,  # Required
    retry_attempts: int = 10,
    bundle_dir: str = None,
) -> list[EvalLog]

# Apply scorers post-hoc
score(
    log: EvalLog,
    scorers: list[Scorer],
    epochs_reducer: Callable = None,
    copy: bool = True,
) -> EvalLog
```

### Epochs Configuration

Epochs allow running each sample multiple times to measure variance or implement pass@k metrics. Use epochs when you need statistical confidence in results or want to measure how often a model can solve a problem given multiple attempts.

```python
Epochs(
    epochs: int,  # Number of repetitions
    reducer: str | ScoreReducer | list = None,  # Score combination method
)
```

---

## Solvers (inspect_ai.solver)

Solvers define the **how** of evaluation—they transform the input prompt into a model response. A solver is a function that takes a `TaskState` (containing messages, tools, etc.) and returns a modified `TaskState`. Solvers can be chained together to create multi-step pipelines (e.g., add system message → apply chain-of-thought → generate response).

### Generation Solvers

Generation solvers invoke the model to produce output. `generate()` is the default solver that calls the model and handles tool use. Use `use_tools()` to make tools available before calling generate.

```python
# Generate model output (default solver)
generate(
    tool_calls: Literal["loop", "single", "none"] = "loop",
    **kwargs,  # GenerateConfig args
) -> Solver

# Inject tools into task state
use_tools(
    *tools: Tool | ToolDef | ToolSource,
    tool_choice: ToolChoice = "auto",
    append: bool = False,
) -> Solver
```

### Prompting Solvers

Prompting solvers modify the conversation before generation. Use these to inject system instructions, apply prompt templates, encourage reasoning (chain-of-thought), or have the model critique its own answers. These are the primary way to implement prompt engineering techniques.

```python
# Apply template with {prompt} placeholder
prompt_template(template: str, **params) -> Solver

# Insert system message
system_message(template: str, **params) -> Solver

# Insert user message
user_message(template: str, **params) -> Solver

# Insert assistant message
assistant_message(template: str, **params) -> Solver

# Encourage reasoning
chain_of_thought(template: str = DEFAULT_COT_TEMPLATE) -> Solver

# Model self-critique
self_critique(
    critique_template: str = None,
    completion_template: str = None,
    model: str | Model = None,
) -> Solver

# Format multiple choice questions
multiple_choice(
    template: str = None,
    cot: bool = False,
    multiple_correct: bool = False,
    max_tokens: int = None,
) -> Solver
```

### Composition Solvers

Composition solvers combine multiple solvers into complex pipelines. Use `chain()` to run solvers sequentially (most common), or `fork()` to run the same sample through different solver pipelines in parallel and compare results.

```python
# Sequential execution
chain(*solvers: Solver | Agent | list[Solver]) -> Solver

# Parallel execution with independent state copies
async fork(state: TaskState, solvers: Solver | list[Solver]) -> TaskState | list[TaskState]
```

### Custom Solver Definition

Create custom solvers when built-in solvers don't meet your needs. A solver receives the current `TaskState` and a `generate` function, modifies the state (e.g., adding messages, processing output), and returns the updated state. Use `@solver` decorator to register it.

```python
@solver
def my_solver(param1: str, param2: int = 10) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Modify state.messages, state.output, etc.
        # Optionally call: state = await generate(state)
        return state
    return solve
```

### TaskState Class

TaskState holds all the data for a single evaluation sample as it flows through solvers. Access `messages` to see/modify the conversation, `output` for the model's response, `tools` for available tools, and `store` for custom state that persists across solvers.

Key attributes:
- `model: str` - Model name
- `sample_id: str | int` - Sample identifier
- `epoch: int` - Current epoch
- `input: str | list[ChatMessage]` - Original input
- `messages: list[ChatMessage]` - Conversation history
- `output: ModelOutput` - Model output
- `tools: list[Tool]` - Available tools
- `completed: bool` - Completion status
- `store: Store` - State storage

---

## Scorers (inspect_ai.scorer)

Scorers determine whether model responses are correct. They compare the model's output against target answers and return a `Score` with a value (CORRECT/INCORRECT/PARTIAL or numeric). Choose deterministic scorers (`match`, `includes`, `exact`) for objective answers, or model-graded scorers (`model_graded_qa`) for subjective evaluation.

### Built-in Scorers

Use these ready-made scorers for common evaluation patterns. `match()` for exact/partial string matching, `includes()` to check for substring presence, `pattern()` for regex extraction, `model_graded_qa()` when you need an LLM to judge correctness.

```python
# Text/number matching
match(
    location: Literal["begin", "end", "any", "exact"] = "end",
    ignore_case: bool = True,
    numeric: bool = False,
) -> Scorer

# Text presence check
includes(text: str | list[str], ignore_case: bool = True) -> Scorer

# Regex extraction
pattern(
    pattern: str,
    ignore_case: bool = True,
    match_all: bool = False,
) -> Scorer

# ANSWER: prefix extraction
answer(format: Literal["letter", "word", "line"] = "letter") -> Scorer

# Multiple choice evaluation
choice() -> Scorer

# F1 score
f1(
    answer_extractor: Callable = None,
    stop_words: list[str] = None,
) -> Scorer

# Exact match with normalization
exact() -> Scorer

# Model-graded Q&A
model_graded_qa(
    template: str = None,
    instructions: str = None,
    grade_pattern: str = None,
    partial_credit: bool = False,
    model: str | Model = None,
) -> Scorer

# Model-graded fact checking
model_graded_fact(
    template: str = None,
    model: str | Model = None,
) -> Scorer

# Combine multiple scorers
multi_scorer(
    scorers: list[Scorer],
    reducer: Callable = None,
) -> Scorer
```

### Custom Scorer Definition

Create custom scorers when you need specialized evaluation logic. The scorer receives `TaskState` (with model output) and `Target` (expected answers), and returns a `Score`. Use `@scorer` decorator with metrics to register it.

```python
@scorer(metrics=[accuracy(), mean()])
def my_scorer(param: str = "default") -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        # state.output.completion contains model response
        # target is the expected answer(s)

        if is_correct(state.output.completion, target):
            return Score(
                value="C",  # CORRECT
                answer=state.output.completion,
                explanation="Matched expected output",
            )
        else:
            return Score(
                value="I",  # INCORRECT
                answer=state.output.completion,
                explanation="Did not match",
            )
    return score
```

### Score Class

A Score represents the result of evaluating a single sample. Use string values "C" (correct), "I" (incorrect), "P" (partial), "N" (no answer) for categorical scoring, or numeric values for continuous scores. Include `answer` and `explanation` for debugging and analysis.

```python
Score(
    value: str | int | float | dict,  # "C", "I", "P", "N" or numeric
    answer: str = None,  # Extracted answer
    explanation: str = None,  # Scoring rationale
    metadata: dict = None,  # Additional data
)
```

### Metrics

Metrics aggregate individual scores into summary statistics. They're specified in the `@scorer` decorator and computed automatically. Use `accuracy()` for pass/fail tasks, `mean()` for numeric scores, and `stderr()` or `bootstrap_stderr()` to report confidence intervals.

```python
accuracy()  # CORRECT=1.0, INCORRECT=0, PARTIAL=0.5
mean()      # Arithmetic mean
std()       # Standard deviation
stderr()    # Standard error
bootstrap_stderr(samples: int = 1000)  # Bootstrap SE
```

### Score Reducers (for epochs)

Score reducers combine multiple scores from the same sample across epochs into a single score. Use `pass_at(k)` for coding benchmarks (probability of solving in k attempts), `max_score()` for best-of-n sampling, or `mean_score()` for average performance.

```python
at_least(k: int, threshold: float = 1.0)  # k scores above threshold
pass_at(k: int)  # Probability of ≥1 correct
max_score()      # Maximum value
mean_score()     # Mean value
median_score()   # Median value
mode_score()     # Most frequent
```

---

## Datasets (inspect_ai.dataset)

Datasets provide the evaluation samples—the questions/prompts and their expected answers. Each sample contains an `input` (what to send to the model) and optionally a `target` (expected answer for scoring). Load from files (CSV, JSON) or Hugging Face, or create samples programmatically.

### Dataset Loaders

Load datasets from various sources. Use `csv_dataset()` or `json_dataset()` for local/remote files, `hf_dataset()` for Hugging Face datasets. The `sample_fields` parameter maps your data's column names to Sample fields.

```python
# CSV file
csv_dataset(
    csv_file: str,  # Path, S3 URL, or HTTPS URL
    sample_fields: FieldSpec | RecordToSample = None,
    auto_id: bool = True,
    shuffle: bool = False,
    limit: int = None,
    dialect: str = "unix",
    delimiter: str = ",",
) -> Dataset

# JSON/JSONL file
json_dataset(
    json_file: str,
    sample_fields: FieldSpec | RecordToSample = None,
    auto_id: bool = True,
    shuffle: bool = False,
    limit: int = None,
    encoding: str = "utf-8",
) -> Dataset

# Hugging Face dataset
hf_dataset(
    path: str,  # Dataset identifier
    split: str = None,
    sample_fields: FieldSpec | RecordToSample = None,
    shuffle: bool = False,
    limit: int = None,
    trust: bool = False,
    cached: bool = True,
    revision: str = None,
) -> Dataset
```

### Sample Class

A Sample is a single evaluation item. At minimum it needs `input` (the prompt). Add `target` for scoring, `choices` for multiple-choice, `metadata` for additional context, and `sandbox`/`files`/`setup` for code execution tasks.

```python
Sample(
    input: str | list[ChatMessage],  # The prompt/question
    target: str | list[str] = None,  # Expected answer(s)
    choices: list[str] = None,  # Multiple choice options
    id: str | int = None,  # Unique identifier
    metadata: dict = None,  # Arbitrary data
    sandbox: str | tuple = None,  # Sandbox config
    files: dict[str, str] = None,  # Associated files
    setup: str = None,  # Setup script
)
```

### FieldSpec Mapping

FieldSpec provides simple column-to-field mapping when your data fields have different names than Sample expects. Use when your CSV/JSON uses names like "question"/"answer" instead of "input"/"target".

```python
FieldSpec(
    input: str = "input",     # Source field for input
    target: str = "target",   # Source field for target
    choices: str = "choices", # Source field for choices
    id: str = "id",          # Source field for id
    metadata: list[str] = None,  # Fields to include in metadata
)
```

### Custom Record-to-Sample Function

For complex transformations (combining fields, filtering, creating multiple samples from one record), pass a function instead of FieldSpec. This gives full control over how raw data becomes Samples.

```python
def record_to_sample(record: dict) -> Sample:
    return Sample(
        input=record["question"],
        target=record["answer"],
        metadata={"category": record["category"]},
    )

dataset = json_dataset("data.json", sample_fields=record_to_sample)
```

### In-Memory Dataset

Create datasets programmatically when you want to generate samples dynamically or don't have a file. Simply pass a list of Sample objects.

```python
MemoryDataset(
    samples: list[Sample],
    name: str = None,
    location: str = None,
)
```

### Dataset Methods

Transform datasets after loading. Use `filter()` to select subsets, `shuffle()` for random ordering (important for reproducibility with `seed`), `shuffle_choices()` to randomize multiple-choice option order and reduce position bias.

```python
dataset.sort(key=lambda s: len(s.input))  # Sort samples
dataset.filter(lambda s: s.metadata["difficulty"] == "hard")  # Filter
dataset.shuffle(seed=42)  # Randomize order
dataset.shuffle_choices(seed=42)  # Randomize choice order
```

---

## Tools (inspect_ai.tool)

Tools extend model capabilities by allowing function calls. The model decides when to call tools based on their descriptions. Tools run in sandboxed environments for safety. Use tools for code execution, web browsing, file manipulation, or any external action the model needs to perform.

### Built-in Tools

Ready-to-use tools for common capabilities. `bash()` and `python()` for code execution, `web_search()` and `web_browser()` for internet access, `text_editor()` for file manipulation. All execute in sandboxes for security.

```python
# Execute bash commands
bash(
    timeout: int = None,
    user: str = None,
    sandbox: str = None,
) -> Tool

# Execute Python code
python(
    timeout: int = None,
    user: str = None,
    sandbox: str = None,
) -> Tool

# Long-running bash session
bash_session(
    timeout: int = None,
    wait_for_output: int = 30,
    user: str = None,
    instance: str = None,
) -> Tool

# File editing
text_editor(
    timeout: int = 180,
    user: str = None,
) -> Tool

# Web search
web_search(
    providers: WebSearchProvider | list = None,
) -> Tool

# Web browser tools (returns list)
web_browser(
    interactive: bool = True,
    instance: str = None,
) -> list[Tool]

# Desktop interaction
computer(
    max_screenshots: int = 1,
    timeout: int = 180,
) -> Tool

# Sandboxed code execution
code_execution(
    providers: CodeExecutionProviders = None,
) -> Tool
```

### Agentic Tools

Tools designed for longer agentic tasks. `memory()` lets the model store/retrieve information across turns, `update_plan()` tracks multi-step progress, `think()` provides a scratchpad for extended reasoning.

```python
# Persistent memory storage
memory(initial_data: dict[str, str] = None) -> Tool

# Task planning
update_plan(description: str = None) -> Tool

# Extended reasoning
think(
    description: str = None,
    thought_description: str = None,
) -> Tool
```

### Custom Tool Definition

Create custom tools when built-in tools don't suffice. The docstring becomes the tool description (shown to the model). The inner function's signature defines the parameters the model can pass. Return a string result.

```python
@tool
def my_tool(param1: str = "default") -> Tool:
    """Tool description for the model.

    Args:
        param1: Description of parameter
    """
    async def execute(arg1: str, arg2: int = 10) -> str:
        # Tool logic here
        result = do_something(arg1, arg2)
        return str(result)

    return execute
```

### Tool Modification

Modify existing tools without redefining them. Use `tool_with()` to change a tool's name, description, or parameter descriptions for better model understanding.

```python
tool_with(
    tool: Tool,
    name: str = None,
    description: str = None,
    parameters: dict[str, str] = None,  # Parameter descriptions
    parallel: bool = None,
) -> Tool
```

### ToolDef Class

ToolDef provides programmatic tool definition with explicit control over all properties. Use when you need to create tools dynamically or from external specifications rather than using the `@tool` decorator.

```python
ToolDef(
    tool: Callable,
    name: str,
    description: str,
    parameters: ToolParams,
    parallel: bool = True,
    viewer: ToolCallViewer = None,
)

# Convert to Tool
tool = my_tooldef.as_tool()
```

### Tool Errors

Use `ToolError` to report failures back to the model without terminating the evaluation. The model sees the error message and can try a different approach. Regular exceptions will fail the entire sample.

```python
# Raise ToolError to report to model (doesn't terminate eval)
raise ToolError("Could not execute: file not found")
```

---

## Agents (inspect_ai.agent)

Agents are autonomous systems that combine models with tools and control loops to solve multi-step tasks. Unlike simple solvers, agents can reason, plan, use tools iteratively, and recover from errors. Use agents for complex tasks requiring multiple actions (e.g., coding challenges, research tasks, system administration).

### Built-in Agents

`react()` implements the ReAct (Reasoning + Acting) pattern—the model reasons about what to do, takes an action (tool call), observes the result, and repeats. `human_cli()` allows a human to solve tasks interactively for baseline comparison.

```python
# ReAct agent
react(
    name: str = None,
    description: str = None,
    prompt: AgentPrompt = None,
    tools: list[Tool] = None,
    model: str | Model = None,
    attempts: AgentAttempts = None,
    submit: AgentSubmit = None,
    on_continue: AgentContinue = None,
    retry_refusals: int = None,
    truncation: str = None,
) -> Agent

# Human CLI agent
human_cli(
    answer: str | Pattern = None,
    intermediate_scoring: bool = False,
    record_session: bool = False,
    user: str = None,
) -> Agent
```

### Agent Execution

Functions for running agents and integrating them into evaluations. Use `as_solver()` to use an agent as your task's solver, `as_tool()` to let one agent call another, or `handoff()` for multi-agent workflows.

```python
# Run agent with input
result = await run(agent, input_messages)

# Handoff to agent (as tool)
handoff(
    agent: Agent,
    description: str = None,
    name: str = None,
    input_filter: MessageFilter = None,
    output_filter: MessageFilter = content_only,
) -> Tool

# Convert agent to solver
solver = as_solver(agent)

# Convert agent to tool
tool = as_tool(agent, agent_kwargs={"param": "value"})
```

### Custom Agent Definition

Build custom agents when you need control over the reasoning loop. Agents receive `AgentState` (messages + output) and return updated state. Implement your own tool selection, error recovery, or multi-step planning logic.

```python
@agent(name="my_agent", description="Custom agent")
def my_agent(config: str = "default") -> Agent:
    async def run(state: AgentState, **kwargs) -> AgentState:
        # Agent logic
        # state.messages contains conversation
        # state.output contains model response
        return state
    return run
```

### Message Filters

Message filters control what context agents see during handoffs. Use `content_only()` to hide internal tool calls and system messages from receiving agents, keeping their context clean.

```python
content_only()   # Remove system msgs, reasoning; convert tool calls to text
remove_tools()   # Strip tool calls
last_message()   # Keep only final message
```

### Agent Bridging (3rd party integration)

Bridges allow integrating third-party agents (like LangChain or AutoGPT) into Inspect evaluations. The bridge intercepts API calls and routes them through Inspect's model interface, enabling consistent logging and evaluation.

```python
# Context manager for external agents
async with agent_bridge(messages) as bridge:
    # Run external agent with "inspect" model
    result = await external_agent(bridge.messages)

# Sandbox proxy server
async with sandbox_agent_bridge(sandbox) as bridge:
    # External agent can call localhost:13131
    pass
```

---

## Models (inspect_ai.model)

The model module provides the interface for interacting with LLMs. Models are typically specified at eval time (e.g., `--model openai/gpt-4`), but you can also get model instances programmatically for custom scorers or multi-model setups. Supports OpenAI, Anthropic, Google, local models, and custom providers.

### Get Model

Retrieve a model instance for direct generation calls. Use `role` to get different models for different purposes (e.g., a cheaper model for grading). Models are memoized—same parameters return the same instance.

```python
get_model(
    model: str | Model = None,
    role: str = None,  # e.g., "grader", "critic"
    default: str = None,
    config: GenerateConfig = None,
    base_url: str = None,
    api_key: str = None,
    **kwargs,
) -> Model
```

### Model Methods

Call `generate()` for single completions, `generate_loop()` when you want automatic tool call resolution. Both return `ModelOutput` containing the response, token usage, and metadata.

```python
# Generate output
output = await model.generate(
    input: str | list[ChatMessage],
    tools: list[Tool] = None,
    **config_overrides,
) -> ModelOutput

# Generate with tool loop
output = await model.generate_loop(
    input: str | list[ChatMessage],
    tools: list[Tool] = None,
    **config_overrides,
) -> ModelOutput
```

### GenerateConfig

Fine-tune generation behavior. Set `temperature` for creativity, `max_tokens` for response length, `stop_seqs` for early termination. Use `response_schema` for structured JSON output from supported models.

```python
GenerateConfig(
    max_retries: int = None,
    timeout: int = None,
    max_connections: int = None,
    max_tokens: int = None,
    temperature: float = None,
    top_p: float = None,
    top_k: int = None,
    stop_seqs: list[str] = None,
    frequency_penalty: float = None,
    presence_penalty: float = None,
    seed: int = None,
    num_choices: int = None,
    logprobs: bool = None,
    parallel_tool_calls: bool = None,
    reasoning_effort: str = None,  # "low", "medium", "high"
    response_schema: ResponseSchema = None,
)
```

### Message Types

Chat messages represent the conversation history. System messages set behavior, user messages are inputs, assistant messages are model responses (may include tool calls), and tool messages return tool results.

```python
ChatMessageSystem(content: str | list[Content])
ChatMessageUser(content: str | list[Content], tool_call_id: str = None)
ChatMessageAssistant(content: str | list[Content], tool_calls: list[ToolCall] = None)
ChatMessageTool(content: str, tool_call_id: str, function: str, error: ToolCallError = None)
```

### Content Types

Content types represent multimodal data within messages. Use `ContentImage`, `ContentAudio`, or `ContentVideo` for multimodal inputs. `ContentReasoning` captures model thinking (for models that expose it).

```python
ContentText(text: str)
ContentImage(image: str, detail: Literal["auto", "low", "high"] = "auto")
ContentAudio(audio: str)  # wav, mp3
ContentVideo(video: str)  # mp4, mpeg, mov
ContentDocument(document: str, filename: str = None)
ContentReasoning(reasoning: str, summary: str = None)
```

### ModelOutput

ModelOutput wraps the model's response with metadata. Access `completion` for the text response, `message` for the full assistant message, `usage` for token counts, and `stop_reason` to understand why generation stopped.

```python
ModelOutput(
    model: str,
    choices: list[ChatCompletionChoice],
    usage: ModelUsage,
    stop_reason: StopReason,
)

# Access completion text
output.completion  # str
output.message     # ChatMessageAssistant
```

### Custom Model Provider

Register custom model providers to integrate unsupported APIs or local models. Implement the `ModelAPI` interface with a `generate()` method that converts Inspect's format to your API's format and back.

```python
@modelapi(name="myapi")
class MyModelAPI(ModelAPI):
    def __init__(self, model_name: str, base_url: str = None, **kwargs):
        super().__init__(model_name, base_url, **kwargs)

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput | tuple[ModelOutput, ModelCall]:
        # Implementation
        pass
```

---

## Utilities (inspect_ai.util)

Utility functions for common operations: state management, resource limits, concurrency control, subprocess execution, and sandbox interactions. These help build robust solvers and tools.

### Store (State Management)

The Store provides key-value storage that persists across solvers within a sample. Use it to pass data between solvers or accumulate results. `store_as()` provides type-safe access via Pydantic models.

```python
# Get current store
s = store()

# Basic operations
s.set("key", value)
value = s.get("key", default=None)
s.delete("key")

# Type-safe store with Pydantic
class MyStore(StoreModel):
    counter: int = 0
    results: list[str] = []

my_store = store_as(MyStore)
my_store.counter += 1
```

### Resource Limits

Enforce boundaries on model usage to prevent runaway costs or infinite loops. Apply limits on messages, tokens, time, or active working time. When exceeded, evaluation continues with a limit indicator rather than failing.

```python
# Context managers for limits
async with message_limit(100):
    pass

async with token_limit(4000):
    pass

async with time_limit(60.0):  # seconds
    pass

async with working_limit(30.0):  # active time only
    pass

# Apply multiple limits
async with apply_limits([
    message_limit(100),
    token_limit(4000),
]):
    pass

# Get current limits
limits = sample_limits()
# limits.token, limits.message, limits.working, limits.time
```

### Concurrency

Control parallel execution to avoid overwhelming APIs or system resources. The `concurrency()` context manager limits how many coroutines can run simultaneously for a named resource (e.g., "api_calls").

```python
# Limit concurrent operations
async with concurrency("api_calls", concurrency=10):
    result = await api_call()

# Run subprocess with concurrency control
result = await subprocess(
    ["command", "arg1"],
    cwd="/path",
    timeout=30,
) -> ExecResult
```

### Sandbox Environment

Sandboxes provide isolated execution environments (Docker, local, etc.) for running untrusted code safely. Access the sandbox to execute commands, read/write files. Required for code execution tasks.

```python
# Get sandbox for current sample
sb = sandbox(name="docker")

# Execute command
result = await sb.exec(
    cmd=["python", "script.py"],
    input="stdin data",
    cwd="/workspace",
    env={"VAR": "value"},
    timeout=60,
) -> ExecResult

# File operations
await sb.write_file("path/file.txt", "content")
content = await sb.read_file("path/file.txt")
```

### Utility Functions

Miscellaneous helpers. `resource()` loads file contents or returns strings as-is. `collect()` runs async tasks in parallel. `throttle()` rate-limits function calls. `span()` groups operations in transcripts for debugging.

```python
# Load resource (file or string)
content = resource("path/or/literal")

# Run async tasks in parallel
results = await collect(task1(), task2(), task3())

# Background execution
background(async_func, *args)

# Throttle function calls
@throttle(seconds=1.0)
async def rate_limited_func():
    pass

# Create transcript span
async with span("operation_name", type="custom"):
    pass
```

---

## Logging (inspect_ai.log)

Evaluation logs capture everything about a run: configuration, samples, messages, scores, and metrics. Use log functions to read results for analysis, modify scores for corrections, or retry failed samples. Logs persist as JSON files for reproducibility.

### Log Operations

Core functions for working with evaluation logs. `list_eval_logs()` finds logs in a directory, `read_eval_log()` loads a complete log, `write_eval_log()` saves modifications. Use `read_eval_log_samples()` generator for memory-efficient processing of large logs.

```python
# List logs
logs = list_eval_logs(
    log_dir: str = "./logs",
    filter: Callable[[EvalLog], bool] = None,
    recursive: bool = True,
    descending: bool = True,
) -> list[EvalLogInfo]

# Read log
log = read_eval_log(
    log_file: str | EvalLogInfo,
    header_only: bool = False,
    resolve_attachments: bool = False,
) -> EvalLog

# Async read
log = await read_eval_log_async(log_file)

# Read single sample
sample = read_eval_log_sample(log_file, id=1, epoch=1)

# Generator for samples (memory efficient)
for sample in read_eval_log_samples(log_file):
    process(sample)

# Write log
write_eval_log(log, location="path/to/log.json")
await write_eval_log_async(log, location="path/to/log.json")
```

### EvalLog Structure

The EvalLog contains the complete record of an evaluation run. Key fields: `status` (success/error/cancelled), `eval` (task config), `results` (aggregated scores/metrics), `samples` (individual sample data with messages and scores).

```python
EvalLog(
    version: int,
    status: Literal["started", "success", "cancelled", "error"],
    eval: EvalSpec,      # Task config, model, dataset info
    plan: EvalPlan,      # Solver pipeline
    results: EvalResults,  # Scores and metrics
    stats: EvalStats,
    error: EvalError,
    samples: list[EvalSample],
    location: str,
)
```

### Score Editing

Modify scores after evaluation without re-running. Use for manual corrections, re-grading with different criteria, or invalidating samples for retry. Changes are tracked with provenance metadata.

```python
# Edit a sample's score
edit_score(
    log: EvalLog,
    sample_id: int | str,
    score_name: str,
    edit: ScoreEdit,
    recompute_metrics: bool = True,
)

# Invalidate samples for retry
log = invalidate_samples(log, sample_uuids=["uuid1", "uuid2"])

# Recompute metrics after edits
recompute_metrics(log)
```

### Log Utilities

Helper functions for log management. `retryable_eval_logs()` identifies failed logs ready for retry, `convert_eval_logs()` changes formats, `bundle_log_dir()` packages logs for web deployment.

```python
# Find retryable logs
retryable = retryable_eval_logs(logs)

# Convert log format
convert_eval_logs(path, to="json", output_dir="converted/")

# Bundle for static deployment
bundle_log_dir(log_dir, output_dir="bundled/")
```

---

## Analysis (inspect_ai.analysis)

Analysis tools convert evaluation logs into pandas DataFrames for statistical analysis and visualization. Extract data at different granularities: evaluation-level, sample-level, message-level, or event-level. Apply transformations to enrich data with model metadata or scoring conversions.

### DataFrame Functions

Convert logs to DataFrames at different granularities. `evals_df()` gives one row per evaluation, `samples_df()` one row per sample, `messages_df()` one row per message, `events_df()` one row per event. Specify columns to control what data is extracted.

```python
import pandas as pd

# Evaluation-level DataFrame
df = evals_df(
    logs: str | list[EvalLog] = None,
    columns: list[Column] = EvalColumns,
)

# Sample-level DataFrame
df = samples_df(
    logs: str | list[EvalLog] = None,
    columns: list[Column] = SampleSummary,
    full: bool = False,  # Include complete sample data
    parallel: bool = False,
)

# Message-level DataFrame
df = messages_df(
    logs: str | list[EvalLog] = None,
    columns: list[Column] = MessageColumns,
    filter: Callable[[ChatMessage], bool] = None,
)

# Event-level DataFrame
df = events_df(
    logs: str | list[EvalLog] = None,
    columns: list[Column] = EventInfo,
    filter: Callable[[Event], bool] = None,
)
```

### DataFrame Transformations

Transformations enrich DataFrames with derived data. Use `model_info()` to add model metadata (release date, organization), `score_to_float()` to convert categorical scores to numbers, `frontier()` to identify best-performing models by date.

```python
# Apply transformations
df = prepare(df, [
    model_info(model_metadata),
    task_info({"task1": "Display Name"}),
    score_to_float("score_value"),
    frontier(),
    log_viewer("sample", url_mappings),
])
```

### Default Column Sets

Pre-defined column sets for common use cases. Use as-is or as starting points for custom column selections.

- `EvalColumns` - Comprehensive eval metadata
- `SampleSummary` - Core sample fields
- `SampleMessages` - Message content
- `SampleScores` - Score details
- `MessageColumns` - Message data
- `EventInfo` - Event metadata

---

## Approval (inspect_ai.approval)

Approvers provide human-in-the-loop or automated review of tool calls before execution. Use for safety-critical evaluations where you want to prevent harmful actions, or to gate sensitive operations behind human review.

### Built-in Approvers

`auto_approver()` automatically approves all tool calls (default behavior). `human_approver()` prompts for interactive review. Use approval policies to apply different approvers to different tools.

```python
# Automatic approval
auto_approver(decision: ApprovalDecision = "approve") -> Approver

# Human review
human_approver(
    choices: list[ApprovalDecision] = ["approve", "reject", "terminate"]
) -> Approver
```

### Approval Decisions

Five possible decisions: `approve` (allow execution), `modify` (change parameters then execute), `reject` (deny but continue evaluation), `terminate` (stop the sample), `escalate` (pass to higher authority).

```python
ApprovalDecision = Literal["approve", "modify", "reject", "terminate", "escalate"]
```

### Custom Approver

Build custom approval logic based on tool call content, conversation history, or external rules. Useful for implementing safety filters or policy enforcement.

```python
@approver(name="my_approver")
def my_approver(threshold: float = 0.5) -> Approver:
    async def approve(
        message: str,
        call: ToolCall,
        view: ToolCallView,
        history: list[ChatMessage],
    ) -> Approval:
        if is_safe(call):
            return Approval(decision="approve")
        else:
            return Approval(
                decision="reject",
                explanation="Tool call deemed unsafe",
            )
    return approve
```

### Approval Policy

Map approvers to specific tools using policies. Use glob patterns to match tool names (e.g., `"bash*"` for all bash-related tools).

```python
ApprovalPolicy(
    approver: Approver,
    tools: str | list[str],  # Tool names or glob patterns
)
```

---

## Events (inspect_ai.event)

Events are fine-grained records of everything that happens during evaluation: model calls, tool executions, state changes, errors. They form the transcript stored in logs. Use events for debugging, detailed analysis, or understanding model behavior step-by-step.

### Event Types

Each event type captures a specific action. `ModelEvent` records API calls, `ToolEvent` records tool executions, `SandboxEvent` records command/file operations. Events include timing and can be organized into hierarchical spans.

| Event | Description |
|-------|-------------|
| `ModelEvent` | Model API call |
| `ToolEvent` | Tool function call |
| `ApprovalEvent` | Tool approval decision |
| `SandboxEvent` | Sandbox execution |
| `InfoEvent` | Custom information |
| `LoggerEvent` | Python logger message |
| `ErrorEvent` | Sample error |
| `SpanBeginEvent` | Span start |
| `SpanEndEvent` | Span end |
| `SampleInitEvent` | Sample processing start |
| `SampleLimitEvent` | Limit reached |
| `StateEvent` | TaskState changes |
| `StoreEvent` | Store changes |
| `ScoreEvent` | Scoring event |

### Event Utilities

Transform flat event sequences into hierarchical trees organized by spans, or flatten trees back to sequences. Useful for building custom visualizations or analysis tools.

```python
# Organize events into spans
tree = event_tree(events)

# Flatten back to sequence
events = event_sequence(tree)
```

---

## Hooks (inspect_ai.hooks)

Hooks let you execute custom code at specific points in the evaluation lifecycle without modifying core evaluation logic. Use for logging, monitoring, custom metrics collection, or integration with external systems (databases, dashboards, alerts).

### Hook Registration

Create a `Hooks` subclass and implement lifecycle methods for the events you care about. Use `@hooks` decorator to register. Hooks are fail-safe—errors don't affect evaluation.

```python
@hooks(name="my_hooks", description="Custom evaluation hooks")
class MyHooks(Hooks):
    def enabled(self) -> bool:
        return True

    async def on_eval_set_start(self, data: EvalSetStart):
        print(f"Starting eval set: {data.eval_set_id}")

    async def on_task_end(self, data: TaskEnd):
        print(f"Task completed: {data.log.status}")

    async def on_model_usage(self, data: ModelUsageData):
        print(f"Tokens used: {data.usage.total_tokens}")
```

### Hook Lifecycle Methods

Methods called at different evaluation stages. Implement only the methods you need—from coarse-grained (eval set, run, task) to fine-grained (sample, model usage).

| Method | Trigger |
|--------|---------|
| `on_eval_set_start(EvalSetStart)` | Eval set begins |
| `on_eval_set_end(EvalSetEnd)` | Eval set ends |
| `on_run_start(RunStart)` | Single eval starts |
| `on_run_end(RunEnd)` | Run completes |
| `on_task_start(TaskStart)` | Task begins |
| `on_task_end(TaskEnd)` | Task ends |
| `on_sample_start(SampleStart)` | Sample starts |
| `on_sample_end(SampleEnd)` | Sample ends |
| `on_sample_scoring(SampleScoring)` | Before scoring |
| `on_model_usage(ModelUsageData)` | Model call completes |

---

## Complete Example

A working example combining custom datasets, solvers, scorers, and tools into a complete evaluation task. This demonstrates the typical structure and how components connect.

```python
from inspect_ai import Task, eval
from inspect_ai.dataset import json_dataset, Sample, FieldSpec
from inspect_ai.solver import chain, system_message, generate, chain_of_thought
from inspect_ai.scorer import model_graded_qa, accuracy, Score, Target, scorer
from inspect_ai.tool import tool, bash, python
from inspect_ai.model import get_model

# Custom dataset
dataset = json_dataset(
    "questions.json",
    sample_fields=FieldSpec(
        input="question",
        target="answer",
    ),
)

# Or programmatic samples
samples = [
    Sample(input="What is 2+2?", target="4"),
    Sample(input="Capital of France?", target="Paris"),
]

# Custom scorer
@scorer(metrics=[accuracy()])
def keyword_scorer(keywords: list[str]) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        response = state.output.completion.lower()
        matches = sum(1 for kw in keywords if kw.lower() in response)
        value = matches / len(keywords) if keywords else 0
        return Score(
            value=value,
            answer=state.output.completion,
            explanation=f"Matched {matches}/{len(keywords)} keywords",
        )
    return score

# Custom tool
@tool
def calculator() -> Tool:
    """Perform mathematical calculations."""
    async def execute(expression: str) -> str:
        try:
            result = eval(expression)  # In production, use safe eval
            return str(result)
        except Exception as e:
            return f"Error: {e}"
    return execute

# Define task
@task
def my_evaluation():
    return Task(
        dataset=dataset,
        solver=chain(
            system_message("You are a helpful assistant."),
            chain_of_thought(),
            generate(),
        ),
        scorer=model_graded_qa(),
        tools=[calculator()],
    )

# Run evaluation
if __name__ == "__main__":
    logs = eval(
        my_evaluation(),
        model="openai/gpt-4",
        limit=10,
    )
    print(f"Accuracy: {logs[0].results.scores[0].metrics['accuracy'].value}")
```

---

## CLI Commands

The `inspect` CLI provides commands for running evaluations, viewing results, and managing logs without writing Python code. Use for quick runs, CI/CD integration, or exploring results interactively.

```bash
# Run evaluation
inspect eval task.py --model openai/gpt-4

# With options
inspect eval task.py --model anthropic/claude-3 --limit 50 --log-dir ./results

# View results
inspect view --log-dir ./results

# List logs
inspect list ./results

# Score existing log
inspect score log.json --scorer my_scorer

# Retry failed
inspect eval-retry ./results
```

##Other notes

If defining a custom metric - make sure that a ValeToFLoat function is always specified as an argument to the metric and used to convert the raw score values. But this will only be necessary for scorers taht use the CORRECT or INCORRECT values.