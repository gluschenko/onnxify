---
name: onnxify-internal
description: "Use this skill when maintaining the Onnxify repository, package docs, and generators rather than consuming the public APIs directly. It covers repository-facing work for the Onnxify package family, including Onnxify, Onnxify.TorchSharp, Onnxify.Safetensors, Onnxify.HuggingFace, Onnxify.ProjectGenerator, Onnxify.ModelGenerator, Onnxify.ML, Onnxify.ML.TorchSharp, and Onnxify.CLI: updating README, NuGet docs, and skill content; editing solution or project wiring under src/; keeping generated skill artifacts in sync; and modifying repository generators such as Onnxify.AgentSkillGenerator, Onnxify.ProjectGenerator, and Onnxify.SourceGenerator."
---

# Onnxify Internal

## Overview

Use this skill for repository maintenance, contributor-facing docs, build/test wiring, and generated-artifact workflows in this repo.

Read [references/repo-map.md](references/repo-map.md) when you need a quick reminder of which project owns which responsibility in `src/`.
Read [references/glossary.md](references/glossary.md) when you need the internal terms or code names used for Onnxify feature work and architecture discussions.
Read [references/roadmap.md](references/roadmap.md) when creating, editing, renaming, or executing tasks under `.roadmap`.
Read [references/generated-artifacts.md](references/generated-artifacts.md) when the task touches generated files, skill docs, protobuf outputs, or build artifacts.
Read [references/finding-torchsharp-porting-candidates.md](references/finding-torchsharp-porting-candidates.md) when you need to identify the highest-value missing `Onnxify.TorchSharp` operators before starting a port.
Read [references/deep-export-feature.md](references/deep-export-feature.md) when you need to port a Python-side ONNXScript Torch conversion into `Onnxify.TorchSharp`.
Read [references/deep-import-feature.md](references/deep-import-feature.md) when you need to add ONNX-to-TorchSharp TorchModule reconstruction support in `Onnxify.ModelGenerator`.
Read [references/deep-import-export-validation-feature.md](references/deep-import-export-validation-feature.md) only when the user explicitly asks you to validate already covered `deep export` or `deep import` operators against the original Python exporter in `third_party/onnxscript`.
Read [references/torchsharp-operator-verification-log.md](references/torchsharp-operator-verification-log.md) when the user wants the already completed parity-validation batches for covered tensor operators or needs to continue the same running validation log.
Read [references/porting-safetensors.md](references/porting-safetensors.md) when you need to port `third_party/safetensors` into `Onnxify.Safetensors`.

For requests like "port more operators", "add 25 unsupported operators", or "what should we port next", do not jump straight into implementation from the observer table alone.
First read [references/finding-torchsharp-porting-candidates.md](references/finding-torchsharp-porting-candidates.md) to rank candidates by model impact, example pain, and available ONNX primitives.
Only after that shortlist exists should you read [references/deep-export-feature.md](references/deep-export-feature.md) and implement the selected operators.

## Quick Start

When handling an internal Onnxify maintenance task:

1. Identify the task shape: repo docs, skill/docs generation, solution or project wiring, project generator work, source-generator work, test infrastructure, or manual playground cleanup.
2. Edit the smallest owning surface first. Change generator code before changing generator output by hand.
3. Prefer `src/Onnxify.Tests` for automated validation, `src/Onnxify.Examples` for curated usage samples, and `src/Onnxify.ConsoleTest` only for manual repros.
4. Keep repository docs and skill instructions aligned when you change user-facing workflows.
5. If a change affects generated artifacts, update the generator, update or add tests, and then refresh generated outputs.

When the task is specifically about TorchSharp operator porting:

1. Start with `references/finding-torchsharp-porting-candidates.md` to choose candidates.
2. Build a shortlist from `Found = yes` and `Coverage = no` rows in `TORCH_OPERATOR_COVERAGE.md`.
3. Prefer candidates that remove manual ONNX graph work in `src/Onnxify.Examples` or unblock existing model families in the repo.
4. Then use `references/deep-export-feature.md` to mirror the chosen ONNXScript converters into `Onnxify.TorchSharp`.
5. Add focused tests in `src/Onnxify.Tests` that cover emitted graph structure, ONNX Runtime session creation, and TorchSharp eager vs ONNX Runtime output parity when executable before moving to the next batch.

When the task is specifically about `Onnxify.ModelGenerator` ONNX-to-TorchModule operator support:

1. Start with `references/deep-import-feature.md` to choose whether the operator belongs in the inline-operator registry or the module-operator registry.
2. Use `third_party/onnxscript` as semantic context by reading the TorchSharp-to-ONNX lowering in reverse.
3. Implement support through a focused `TorchModuleInlineOperator` or `TorchModuleOperator` subclass instead of adding a central switch-case or a duplicated hard-coded support list.
4. Add focused source-generator smoke tests in `src/Onnxify.Tests/OnnxModelGeneratorTests.cs`.
5. When the operator participates in deep import/export roundtrips, include ONNX Runtime session creation through `OnnxRuntimeCompatibilityAssert` so valid-looking ONNX that lacks runtime kernel support fails in repo tests.
6. Refresh `TORCH_OPERATOR_COVERAGE.md` and generated skill references when `[TorchSharpOp(...)]` coverage changes.

When the task is specifically about validating an existing TorchSharp exporter against ONNXScript:

This workflow is opt-in.
Do not start it just because the task mentions Torch ops, coverage, porting, or ONNXScript.
Use it only when the user explicitly asks to validate, compare, audit, or check parity of already existing `Onnxify.TorchSharp` operators.

1. Start with `TORCH_OPERATOR_COVERAGE.md` to get the exact Torch op spelling.
2. Confirm support in `.agents/skills/onnxify/references/torchsharp-converters/index.md`.
3. Open the linked generated converter page to get the exact C# signature and source file.
4. Trace the real exporter implementation in `src/Onnxify.TorchSharp`, including semantic helper methods it calls.
5. Then use `references/deep-import-export-validation-feature.md` to compare that behavior against the Python exporter in `third_party/onnxscript`.
6. If the task is about continuing or reviewing the existing documented validation batches, open `references/torchsharp-operator-verification-log.md` before starting the next wave and keep extending its combined operator table.

## Compiler Skill References

For OXY-019 and subtasks OXY-020—OXY-027, read the relevant dedicated pages before implementation:

- [Compiler architecture and implementation](references/compiler-architecture.md): project ownership, dependency direction, compiler phases, contracts, and migration boundaries.
- [Compiler roundtrip test methodology](references/compiler-roundtrip-testing.md): `Onnxify.Compiler.Tests`, upstream test sources, required source comments, paired directional verification, and complete operator-family solutions.

## Core Principles

- Treat repository maintenance as a separate concern from library feature work. Use `$onnxify` for API semantics and `$onnxify-internal` for repo structure, docs, skills, and generators.
- Change source-of-truth files instead of patching generated outputs directly whenever a generator already owns that output.
- Keep skill install instructions, repo layout descriptions, and actual folder structure synchronized.
- Keep package-facing docs under `.docs` organized by purpose, and keep the documented layout aligned with the actual NuGet packaging flow.
- Keep placeholder or future-facing projects small unless the user explicitly asks to expand them.
- Prefer focused, repo-consistent edits over broad reorganizations. This repo is still evolving.

## Typed ONNX Nodes By Default

- Prefer the generated `Onnxify.<Operator>` node for an ONNX operator when the generated representation preserves the exact schema form required by the model's imported opset. Construct it through its generated input/output options; in the compiler, use `CompilerOperator<TNode>` and register schema reconstruction in `CompilerTypedNodeFactory`.
- Keep `CompilerTypedNodeFactory.Create<TNode>` typed. Do not add a generic `OnnxNode` fallback or optional operator-name/domain arguments to make an untyped node fit the typed factory.
- Do not declare a standard operator's `NodeType` as `typeof(OnnxNode)` when Onnxify generates its type. Generated node classes inherit from `OnnxNode`; check exact runtime type or the generated type rather than treating the base class as the operator representation.
- Before a typed-node migration, inspect the operator's ONNX schema history and the model's imported opset. Generated classes may model a latest or union schema; typed construction can add defaults, change input counts, or convert a legacy attribute into a newer input form.
- Check known transitions such as Cast-24 (adds `round_mode`; `to` remains an attribute), Clip-11 (bounds attributes to inputs), Reshape-14 (`allowzero`), Shape-15 (`start`/`end`), and Squeeze/Unsqueeze/ReduceSum-13 (axes attribute to input).
- Preserve opset-aware compatibility branches and legacy attributes. If typed projection changes or cannot represent the imported node's exact wire structure, keep that raw node as the operation's single stored node and re-emit it unchanged; create a typed projection only transiently for compiler-side interpretation. Do not store a second `OriginalNode` beside the typed node. Do not delete a compatibility branch or generic-node fallback solely to reduce `OnnxNode` usage; retire it only after round-trip coverage proves the behavior for all affected opset forms.
- Before directly constructing `OnnxNode`, check whether the generated schema can represent the operator and its attributes. If the type is missing, inspect and update the source-generator schema inputs when appropriate.
- Direct `OnnxNode` construction is an exceptional escape hatch for cases with no generated representation, such as a compiler-owned custom-domain identity that must preserve its operator name for round-trip recognition, or an imported schema form that generated construction would rewrite. Isolate the exception, document why typed emission changes the wire form, and add focused coverage for the preserved semantics.
- A generic node received while importing a model is not by itself a reason to create another generic node. First compare the typed projection's inputs, outputs, attributes, defaults, and metadata with the imported node. Keep the raw form when any difference would affect opset compatibility or semantics.

## Ownership Rules

- Put library semantics in `src/Onnxify` and `src/Onnxify.TorchSharp`, not in docs-only or sample-only projects.
- Keep core ONNX model I/O centered in `src/Onnxify/OnnxModel.cs`. File APIs should remain consistent with the stream APIs: `FromFile(...)` / `FromFileAsync(...)` configure path-relative external data, while `FromStream(...)` / `FromStreamAsync(...)` rely on caller-provided `OnnxModelBaseOptions.DataLocation` when external tensor data needs a base path.
- Put repository-facing generation logic in `src/Onnxify.AgentSkillGenerator`, `src/Onnxify.ProjectGenerator`, or `src/Onnxify.SourceGenerator`, depending on ownership.
- Put durable automated checks in `src/Onnxify.Tests`.
- Put walkthroughs, install notes, and contributor-facing explanations in `README.md` or skill docs under `.agents/skills`.
- Put NuGet package readmes in `.docs/nuget/<PackageName>.md` and NuGet release notes in `.docs/nuget/release-notes/<PackageName>.md`.
- Treat `src/out` as build output, not as an editing target, unless the task is explicitly about the native build pipeline.

## Docs Layout

- Treat `.docs/nuget` as the source of truth for package-facing Markdown that ships with or describes NuGet packages.
- Keep one package README per published package at `.docs/nuget/<PackageName>.md`.
- Keep one release-notes file per published package at `.docs/nuget/release-notes/<PackageName>.md`.
- When documenting package baselines, keep README and skill wording aligned: core `Onnxify` currently uses standard ONNX opset 25 and IR version 11 by default, and `Onnxify.TorchSharp` currently references `TorchSharp` `0.107.0`.
- Treat `.docs/nuget/release-notes` as the home for NuGet package release notes in this repository, and keep each Markdown filename aligned with the corresponding package name.
- When changing package metadata conventions, update `src/Directory.Build.props` and `.docs` together so packaging behavior and repository docs do not drift apart.
- If a `.docs` subfolder becomes obsolete after a metadata-layout change, remove it or document why it still exists.

## Code Style

- These C# formatting rules apply to all code in the repository, regardless of package or domain.
- Prefer explicit multi-line wrapping for long or intentionally expanded method and constructor declarations and invocations.
- Keep short calls with up to three arguments on one line when they fit, including constructor initializers such as `: base(name)`.
- For method and constructor invocations with more than three arguments, name every argument and put each argument on its own line. Put the trailing closing parenthesis on its own line, followed by the call's semicolon or enclosing delimiter.
- For method and constructor declarations with more than three parameters, put each parameter on its own line and put the closing parenthesis on its own line.
- When a multi-line invocation is a tuple element, prefer keeping the tuple opener with its first element and put both closing parentheses together after the invocation arguments, as `)),`. If the tuple itself is formatted vertically, put the invocation and tuple closes on separate lines. Keep simple single-line invocations together with their tuple close, for example `("status", GetStatus()),`.
- Name constants in C++-style uppercase snake case rather than PascalCase.
- Assign an explicit numeric value to every enum member, including the first member; never rely on implicit enum numbering. Use `0` for `Unknown`, `None`, `Undefined`, or another intentional default/sentinel value; start at `1` when zero is not a valid member. Keep existing wire/public values stable unless a deliberate contract change is required, and use explicit powers of two for `[Flags]` enums.

Preferred declaration style:

```csharp
public Report CreateReport(
    string title,
    IReadOnlyList<ReportSection> sections,
    ReportFormat format,
    DateTimeOffset generatedAt
)
{
    return new Report(
        title: title,
        sections: sections,
        format: format,
        generatedAt: generatedAt
    );
}
```

Preferred method invocation style:

```csharp
var report = CreateReport(
    title: "Daily summary",
    sections: BuildSections(
        source: source,
        includeArchived: false
    ),
    format: ReportFormat.Markdown,
    generatedAt: clock.GetUtcNow()
);
```

Constructor declarations and invocations follow the same rule:

```csharp
public Report(
    string name,
    string title,
    IReadOnlyList<ReportSection> sections,
    ReportFormat format,
    DateTimeOffset generatedAt
) : base(name)
{
    // Assign the report properties.
}

var report = new Report(
    name: "daily-summary",
    title: "Daily summary",
    sections: BuildSections(source),
    format: ReportFormat.Markdown,
    generatedAt: clock.GetUtcNow()
);
```

For a multi-line call inside a tuple, prefer this layout:

```csharp
var sections = new[]
{
    ("overview", CreateSection(
        title: "Overview",
        items: FilterItems(report.Items)
    )),
    ("status", GetStatus())
};
```

If the tuple itself needs vertical layout, use this form:

```csharp
var section = (
    "overview",
    CreateSection(
        title: "Overview",
        items: FilterItems(report.Items)
    )
);
```

Apply the same closing-parenthesis layout to other nested method calls:

```csharp
var path = ResolvePath(
    root: configuration.RootPath,
    fileName: GetReportFileName(
        date: clock.GetUtcNow(),
        format: ReportFormat.Markdown
    ),
    createDirectory: true,
    overwrite: false
);
```

The same general C# rules apply to TorchSharp model code:

```csharp
_features = Sequential(
    ("stem", Sequential(
        ("conv", Conv2d(
            inputChannels: 3,
            outputChannels: 16,
            kernel_size: 3,
            stride: 2,
            padding: 1
        )),
        ("bn", BatchNorm2d(16)),
        ("relu6", ReLU6())
    )),
    ("depthwise", Conv2d(
        inputChannels: 16,
        outputChannels: 16,
        kernel_size: 3,
        stride: 1,
        padding: 1,
        groups: 16
    )),
    ("pointwise", Conv2d(16, 32, kernel_size: 1)),
    ("pool", AdaptiveAvgPool2d(1)),
    ("flatten", Flatten())
);
```

Avoid this style when using vertical argument layout:

```csharp
public Report CreateReport(
    string title,
    IReadOnlyList<ReportSection> sections,
    ReportFormat format,
    DateTimeOffset generatedAt)
{
    return new Report(title, sections, format, generatedAt);
}

var report = CreateReport(
    "Daily summary",
    sections,
    ReportFormat.Markdown,
    clock.GetUtcNow());
```

Preferred constant naming:

```csharp
private const long INLINE_TENSOR_ELEMENT_THRESHOLD = 20L;
```

Avoid this constant naming style:

```csharp
private const long InlineTensorElementThreshold = 20L;
```

## Common Task Mapping

- Update the public repo description or install instructions: start with `README.md`.
- Add or refine Codex guidance for library users: start with `.agents/skills/onnxify`.
- Add or refine Codex guidance for repo maintainers: start with `.agents/skills/onnxify-internal`.
- Find the next best TorchSharp operator to port: start with `references/finding-torchsharp-porting-candidates.md`, then inspect `TORCH_OPERATOR_COVERAGE.md`.
- Port an ONNXScript Torch conversion into `Onnxify.TorchSharp`: if the user did not name the operator explicitly, first use `references/finding-torchsharp-porting-candidates.md`; then use `references/deep-export-feature.md`.
- Add ONNX-to-TorchSharp TorchModule support in `Onnxify.ModelGenerator`: start with `references/deep-import-feature.md`, then choose `Services/TorchModuleInlineOperators` or `Services/TorchModuleOperators` based on whether the generated code should be an inline expression or private module field.
- Validate an existing `deep export` or `deep import` operator against ONNXScript: only do this when the user explicitly asks for validation/parity checking of already supported operators; then start with `TORCH_OPERATOR_COVERAGE.md` and use `references/deep-import-export-validation-feature.md`.
- Need the already written parity-validation batch reports for covered tensor operators: open `references/torchsharp-operator-verification-log.md`.
- For requests like "port 10/25/50 more operators", treat candidate selection as a required first phase, not an optional nicety.
- Port `third_party/safetensors` into `Onnxify.Safetensors`: start with `third_party/safetensors/safetensors/src`, then use `references/porting-safetensors.md`.
- Fix generated operator or TorchSharp converter docs: start with `src/Onnxify.AgentSkillGenerator`, then refresh `.agents/skills/onnxify/references`.
- Adjust the generated-project output or C# scaffolding shape: start with `src/Onnxify.ProjectGenerator` and `src/Onnxify.Tests/OnnxProjectGeneratorTests.cs`.
- Adjust source-generation inputs or linked schema models: inspect `src/Onnxify.SourceGenerator` and any linked model files before changing consuming projects.
- Reorganize solution structure or project references: inspect `src/Onnxify.slnx` and the relevant `*.csproj` files together.
- Need a manual repro or scratch integration: use `src/Onnxify.ConsoleTest`, but do not treat it as the final validation surface.
- Need a polished sample or end-to-end usage example: use `src/Onnxify.Examples`.
- Need to touch the native ONNX schema extraction pipeline: inspect `src/Onnxify.OperatorSchemaGenerator` and related CMake files.

## Generated Artifact Workflow

- Do not hand-edit `.agents/skills/onnxify/references/operators/*` or `.agents/skills/onnxify/references/torchsharp-converters/*` if the change should come from `src/Onnxify.AgentSkillGenerator`.
- If you change generator behavior, add or update tests in `src/Onnxify.Tests/AgentSkillGeneratorTests.cs`.
- If you change project generation behavior, add or update tests in `src/Onnxify.Tests/OnnxProjectGeneratorTests.cs`.
- If the task is only about static prose in `SKILL.md`, `README.md`, or `agents/openai.yaml`, edit those files directly.
- If a new user-visible feature changes what a NuGet package can do, update the matching `.docs/nuget/release-notes/<PackageName>.md` file in the same task instead of leaving release notes for later.
- If one feature affects multiple published packages, update every affected package's release-notes file rather than recording the change in only one place.

## Validation Checklist

- Did the edit touch the true owning project rather than only a downstream generated file?
- Did docs, skill instructions, and actual commands still agree after the change?
- If package behavior or package-facing metadata changed, did you update the relevant `.docs/nuget` README and `.docs/nuget/release-notes` files?
- If generated output changed, did you update generator code and the closest generator tests?
- If solution or project wiring changed, did you inspect both `src/Onnxify.slnx` and the affected `*.csproj` files?
- If model I/O changed, did you cover both file and stream surfaces where relevant, including async overloads and `DataLocation` behavior for external data?
- If deep import/export roundtrip behavior changed, did the tests create an ONNX Runtime `InferenceSession` via `OnnxRuntimeCompatibilityAssert`, not only compare graph structure or generated TorchSharp output?
- If a deep-export converter changed, did tests compare TorchSharp eager output with ONNX Runtime output on deterministic representative inputs when executable?
- If a deep-import printer/converter changed, did tests compile generated code, execute generated TorchSharp when executable, deep-export back to ONNX, and compare original-vs-roundtripped ONNX Runtime outputs when possible?
- If the task changed only playground or sample code, did you avoid implying that production behavior changed too?
- If the task introduced a new internal workflow, did you document it in the most discoverable place?
- If compiler work was performed, apply the checks in [compiler architecture](references/compiler-architecture.md) and [compiler roundtrip testing](references/compiler-roundtrip-testing.md).
