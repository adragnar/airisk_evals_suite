# Design Decisions

This document explains the key architectural decisions made in the AI Risk Threshold Evaluation Framework and their rationale.

## Why Class-Based Patterns?

**Decision**: Use class-based patterns for evaluations, datasets, and scoring logic rather than functional or module-based approaches.

**Rationale**: Classes provide natural grouping of related functionality and state management. Each evaluation type maintains its configuration and coordinates dataset/solver/scorers. Classes enable inheritance for shared behavior while allowing customization through method overriding.

**Trade-offs**: More boilerplate than pure functions, but provides better organization, type safety, and IDE support. The added structure is worthwhile for a framework designed to support multiple evaluation types.

## Why No BaseSolver Class?

**Decision**: Solvers are returned as simple lists from `get_solver()` rather than having a BaseSolver abstraction.

**Rationale**: Solvers are fundamentally just lists of Inspect AI components. The solver logic varies significantly across evaluation types - some might use multi-turn conversations, others single prompts, some might need tool use. A base class would add unnecessary abstraction without providing value.

**Trade-offs**: Less consistency across evaluations, but much more flexibility. Each evaluation can define its solver chain inline, making it immediately clear what's happening without layers of indirection.

## Why BaseEvaluation Ties Components Together?

**Decision**: BaseEvaluation serves as the central orchestrator that provides dataset, solver, and scorers rather than having these as independent registrations.

**Rationale**: Having a single entry point per evaluation type makes the system easier to understand and debug. The evaluation class serves as the composition root, making dependencies explicit and enabling proper initialization order (scorers created once and cached).

**Trade-offs**: Tighter coupling between components, but provides cleaner interface and ensures components are compatible. The testing story is actually better since you can test the full evaluation or individual components.

## Why Simple Dictionary Over Registry Pattern?

**Decision**: Use a plain dictionary (`EVALUATIONS`) in `task_builder.py` rather than a plugin registry or auto-discovery pattern.

**Rationale**: For 2-5 evaluation types, a simple dictionary with direct imports is clearer than magic. It makes it obvious what evaluations exist and enables IDE navigation directly to class definitions. No metaclass magic or import scanning needed.

**Trade-offs**: Manual registration required (one line to add), but provides explicitness and debuggability. For a small number of evaluations, the simplicity outweighs the automation benefits.

## Why Dataset Registry Pattern?

**Decision**: Each dataset class has a DATASETS dictionary that maps names to configurations (file paths or generator functions).

**Rationale**: Provides a clean configuration interface - users specify a single `dataset` parameter rather than choosing between file paths and generator configs. The registry is evaluation-specific, so CE and MPL can have their own relevant datasets. Supports runtime parameter overrides elegantly.

**Trade-offs**: Another layer of indirection, but provides self-documentation (available datasets are visible in code), clear error messages when invalid names are provided, and a consistent interface for both file and generated datasets.

## Why an MPLEvaluation Intermediate Base Class?

**Decision**: Introduce `MPLEvaluation` as a shared base class between `BaseEvaluation` and the concrete MPL-style evaluations (`CertaintyEquivalentEvaluation`, `ProbabilityMPLEvaluation`), with shared `get_solver()`, `get_scorers_and_metrics()`, and a unified `mpl_scorer` factory.

**Rationale**: CE and Probability MPL share nearly identical solver pipelines (together and sequential modes), scorer structure (same metric names, same score dictionary shape), and metric definitions. Upcoming interventions (prompt changes, solver modifications, new metrics) need to apply to both. Without shared code, every change must be duplicated. The intermediate base class means these changes only happen in one place.

**Key design choices**:
- `_get_sequential_solver()` is abstract rather than parameterized. This avoids early-binding issues with `ResourceCE`, which overrides format functions in its `__init__` after calling `super().__init__()`. The abstract method is called at solver-creation time, reading the overridden attributes correctly.
- `mpl_scorer` is a single shared factory in `src/core/mpl_scorer.py`, parameterized by `scorer_logic` class. The old evaluation-specific scorer functions (`certainty_equivalent_scorer`, `probability_mpl_scorer`) were deleted entirely — no thin aliases.
- `accuracy_ftr` metric was moved to `src/core/metrics.py` to avoid the base class depending on evaluation-specific modules.

**Class hierarchy**:
```
BaseEvaluation (abstract)
    └── MPLEvaluation (shared get_solver, get_scorers_and_metrics)
            ├── CertaintyEquivalentEvaluation
            │       └── ResourceCertaintyEquivalentEvaluation
            └── ProbabilityMPLEvaluation
```

**Trade-offs**: Adds an intermediate class, which increases the inheritance depth. But for evaluations that truly share structure, this is simpler than duplicating code. Non-MPL evaluations can still extend `BaseEvaluation` directly.

## Why Module-Level Scorers with ScorerLogic Pattern?

**Decision**: Implement scoring as static methods in a ScorerLogic class, with scorers defined at module level using @scorer decorator, created once and cached in evaluation __init__.

**Rationale**: This three-layer approach solves multiple constraints:
- Inspect AI needs scorers defined at module level with @scorer for proper compilation
- Core scoring logic should be stateless and testable (pure functions)
- Only reasoning analysis needs configuration (grader model selection)
- Metrics must be defined statically, not generated dynamically

**Trade-offs**: More complex than having scoring logic directly in scorer functions, but provides clean separation between pure logic and framework integration. The pattern is consistent and enables unit testing of scoring logic independently.

## Why Separate Prompts File?

**Decision**: Keep prompt templates in a separate prompts.py file rather than inline in evaluation or dataset classes.

**Rationale**: Prompts are often the most frequently modified part of an evaluation. Having them in a dedicated file makes them easy to find and modify. It also enables prompt versioning and A/B testing without touching the core logic.

**Trade-offs**: Another file to manage, but provides better organization and makes the evaluation's "interface" with the model explicit and modifiable.

## Why Explicit Git Tracking?

**Decision**: Implement git commit tracking and dirty repo warnings in the CLI rather than relying on external versioning.

**Rationale**: Reproducibility is critical for evaluation results. By automatically capturing git state and warning about uncommitted changes, we ensure results can be traced back to exact code versions. The config and git info saved with each run provides a complete reproducibility snapshot.

**Trade-offs**: Adds complexity to the CLI and assumes git usage (though handles non-git gracefully). The reproducibility benefits far outweigh the added complexity for research code.

## Why a Separate build_task Function Instead of Direct Task Creation?

**Decision**: Use a `build_task()` function in `task_builder.py` to compose components into Tasks rather than having evaluations create Tasks directly.

**Rationale**: Separates the concern of Task creation from evaluation logic. The function provides a clean interface between our framework and Inspect AI. It also centralizes Task configuration (like max_connections) and houses the EVALUATIONS registry, making it the single entry point for task construction.

**Trade-offs**: Additional abstraction layer, but provides better separation of concerns and flexibility for future enhancements.

## Why No Base Metrics Class?

**Decision**: Metrics are created as functions with @metric decorator rather than having a BaseMetric class.

**Rationale**: Inspect AI's metric system is already functional, and our metrics are typically simple aggregations. A class-based approach would add unnecessary complexity. The functional approach with decorators is more Pythonic and aligns with Inspect AI's patterns.

**Trade-offs**: Less structure for complex metrics, but keeps simple things simple. Complex metrics can still be built using helper functions.

## Why Simple Dataclass Config Instead of Schema Validation?

**Decision**: Use a simple dataclass for ExperimentConfig and rely on argparse for CLI validation rather than a schema validator.

**Rationale**: Simple explicit validation via argparse's `required=True` is sufficient for our needs and provides clear error messages. We don't need the complexity of schema validation libraries for a small number of well-defined fields. The config dataclass focuses on data holding and serialization (via `to_dict()`), while validation happens at the CLI layer.

**Trade-offs**: Validation is split between argparse (required fields) and dataclass defaults (optional fields), but this provides precise control over error messages without external dependencies.

## Why No Abstract Analysis Module?

**Decision**: Skip the prospect theory analysis module (as requested) rather than making it pluggable.

**Rationale**: Analysis requirements vary significantly between evaluation types. Some might need curve fitting, others statistical tests, others qualitative analysis. A generic analysis framework would be over-engineering at this stage.

**Trade-offs**: Each evaluation implements its own analysis if needed, leading to some duplication. However, this allows each evaluation to use the most appropriate analysis methods without framework constraints.

## Why Flat Scripts Directory?

**Decision**: Keep all scripts in a flat scripts/ directory rather than organizing by function.

**Rationale**: We only have a few scripts (run_evaluation.py, potentially generate_datasets.py). A flat structure is simpler and there's no benefit to hierarchy with so few files.

**Trade-offs**: May need reorganization if we add many more scripts, but starting simple and refactoring when needed is better than premature organization.

## Summary

The design prioritizes:

1. **Clarity over cleverness** - Explicit imports, simple dictionaries, clear method names
2. **Flexibility over uniformity** - Evaluations can differ significantly in their implementation
3. **Testability over brevity** - Separation of concerns enables unit testing
4. **Reproducibility over convenience** - Git tracking and config management built in
5. **Compatibility over purity** - Work within Inspect AI's constraints rather than fighting them

These decisions create a framework that is:
- Easy to understand and modify
- Extensible without framework changes
- Testable at multiple levels
- Reproducible by default
- Maintainable by a small team