# Onnxify.Compiler

`Onnxify.Compiler` is the shared compiler layer for bidirectional transformations between C# TorchSharp computation and ONNX graphs.

## Install

```bash
dotnet add package Onnxify.Compiler
```

The compiler package is also brought in transitively by the Onnxify consumer packages that integrate with the shared compiler boundary.

## Current Scope

The package provides compiler-owned source, sink, and session contracts plus the compiler computation tree used by both directions. The tree includes typed tensor/value metadata, dimensions, literals, state members, ONNX nodes, nested graphs, model metadata, quantization annotations, module calls, reusable blocks, ordered C# syntax, capability classifications, and stage-aware diagnostics. `CompilerOnnxNode` retains the source span alongside its mutable `OnnxNode` payload.

### ONNX nodes in the computation tree

Mapped operations carry the generated Onnxify node class, so consumers can inspect typed inputs and attributes. Unknown operators remain base `OnnxNode` instances and can be passed through without compiler-owned operator semantics.

```csharp
var step = tree.Operations.OfType<CompilerOnnxNode>().Single();
if (step.Node is Onnxify.Gemm gemm)
{
    Console.WriteLine($"Gemm transB={gemm.TransB}, alpha={gemm.Alpha}");
}
```

Code that previously read `CompilerOperation.Inputs`, `Outputs`, `Attributes`, or `Descriptor` should use `CompilerOnnxNode.Node` for the typed ONNX payload and `CompilerOnnxNode.Descriptor` for mapping capability and constraints. The wrapper also retains the original source span. Unknown operations can be distinguished with `step.Node.GetType() == typeof(OnnxNode)`.

The ONNX frontend and backend are available through `Compiler.CreateTreeFromOnnx(...)`, `Compiler.GenerateOnnx(...)`, and `Compiler.GenerateOnnxGraph(...)`. File, stream, asynchronous, in-memory, sparse initializer, typed attribute, and nested graph round-trips are represented through the compiler computation tree and return `CompilerResult<T>` diagnostics.

```csharp
var imported = Compiler.CreateTreeFromOnnx("model.onnx");
if (!imported.IsSuccess || imported.Value is null)
{
    foreach (var diagnostic in imported.Diagnostics)
    {
        Console.WriteLine($"{diagnostic.Code}: {diagnostic.Message}");
    }

    throw new InvalidOperationException("ONNX import did not produce a computation tree.");
}

var emitted = Compiler.GenerateOnnx(imported.Value);
if (!emitted.IsSuccess || emitted.Value is null)
{
    throw new InvalidOperationException("ONNX generation did not produce a model.");
}

emitted.Value.Save("roundtripped.onnx", overwrite: true);
```

Unknown operators can be preserved as generic ONNX operations with an `Unsupported` warning. The compiler currently maps activations, selected pointwise operators, `MatMul`, and `Gemm`; remaining operator families are tracked in the roadmap. The non-standard `Trunc` form has no generated ONNX schema class and therefore uses a generic node payload.

`CompilerOptions` adds opt-in extension points and observation callbacks without changing existing overloads. The default error mode is permissive: a declined extension is skipped and an exception is reported as a warning before trying the next extension or built-in handler. Equal highest priorities report ambiguity and select the built-in handler. Strict mode upgrades extension exceptions and ambiguity to errors.

```csharp
var options = new CompilerOptions
{
    ErrorMode = CompilerErrorMode.Strict,
    DiagnosticCallback = diagnostic => logger.LogWarning("{Code}: {Message}", diagnostic.Code, diagnostic.Message),
    IntermediateRepresentationCallback = tree => Inspect(tree),
    EnableRuntimeReflection = false,
};
options.Extensions.Add(myScanner);
options.Extensions.Add(myPrinter);

var result = Compiler.CreateTreeFromTorchSharp(source, options);
```

Compiler extensions implement `ICompilerMetadataProvider`, `ICompilerModuleExporter`, `ICompilerSourceScanner`, `ICompilerOutputPrinter`, or `ICompilerMethodLowering`; they are registered through `CompilerOptions.Extensions` and ordered by descending `Priority`.

The C# TorchSharp frontend accepts either source text or a compiler-neutral descriptor created by
`Onnxify.TorchSharp`. The compiler decompiles only the requested method, scans the supported syntax
subset into a compiler computation tree, and reports unsupported dynamic syntax as diagnostics:

```csharp
using Onnxify.Compiler;
using Onnxify.TorchSharp;

CSharpTorchSharpSource source = module.CreateCompilerSource();
CompilerResult<CompilerComputationTree> tree =
    Compiler.CreateTreeFromTorchSharp(source);

if (tree.IsSuccess && tree.Value is not null)
{
    CompilerResult<IFile[]> generated = Compiler.GenerateCSharp(tree.Value);
    if (!generated.IsSuccess || generated.Value is null)
    {
        throw new InvalidOperationException("C# generation did not produce file artifacts.");
    }

    foreach (var file in generated.Value)
    {
        if (file is SourceCodeFile source)
        {
            File.WriteAllText(source.Name, source.Content);
        }
        else if (file is BinaryFile binary)
        {
            File.WriteAllBytes(binary.Name, binary.Data.ToArray());
        }
    }
}
else
{
    throw new InvalidOperationException("TorchSharp import did not produce a computation tree.");
}
```

When importing source text, declare tensor contracts with class-level `ModuleInput` and
`ModuleOutput` attributes from `Onnxify.TorchSharp`. The compiler reads these attributes from the
syntax tree, so this path does not need a separate input/output descriptor argument. For compiled
modules, `TorchSharpCompilerAdapter` reads the same attributes through reflection. C# source emitted
by the compiler also includes them for tensor values with a supported TorchSharp scalar type.

```csharp
using Onnxify.TorchSharp;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

[ModuleInput("input", torch.ScalarType.Float32, "batch", 3, 96, 96)]
[ModuleOutput("output", torch.ScalarType.Float32, "batch", 10)]
public sealed class MiniMobileNet : Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> _features;
    private readonly Module<Tensor, Tensor> _classifier;

    public MiniMobileNet() : base(nameof(MiniMobileNet))
    {
        _features = Sequential(
            ("stem",
                Sequential(
                    ("conv", Conv2d(3, 16, kernel_size: 3, stride: 2, padding: 1)),
                    ("bn", BatchNorm2d(16)),
                    ("relu6", ReLU6())
                )
            ),
            ("depthwise1",
                Sequential(
                    ("conv", Conv2d(16, 16, kernel_size: 3, padding: 1, groups: 16)),
                    ("bn", BatchNorm2d(16)),
                    ("relu6", ReLU6())
                )
            ),
            ("pointwise1", Conv2d(16, 32, kernel_size: 1)),
            ("depthwise2", Conv2d(32, 32, kernel_size: 3, stride: 2, padding: 1, groups: 32)),
            ("pointwise2", Conv2d(32, 64, kernel_size: 1)),
            ("pool", AdaptiveAvgPool2d(1)),
            ("flatten", Flatten())
        );
        _classifier = Linear(64, 10);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        return _classifier.forward(_features.forward(input));
    }
}
```

The OXY-023 backend emits TorchSharp module code, including ordered declarations, assignments,
returns, arrays, tuples, indexers, static `if`/`foreach`, helper blocks, and reusable module calls.
`GenerateCSharp` returns a file bundle. Select `CompilerWeightStorageKind.Onnx` to make generated
modules load initializer weights by name from the original ONNX file, or `Safetensors` to also
receive a typed `.safetensors` artifact. Generated modules with weights take the chosen weights file
path in their constructor and validate names, dtypes, and shapes. Generated C# never embeds weight
values. ONNX mode requires the `Onnxify` runtime package; Safetensors mode requires both `Onnxify`
and `Onnxify.Safetensors`, in addition to TorchSharp. Generated tensor contract attributes also
require the `Onnxify.TorchSharp` package.

The dependency direction is intentionally one-way:

```text
Onnxify.Compiler -> Onnxify
Onnxify.Compiler -> Onnxify.Safetensors
Onnxify.ModelGenerator -> Onnxify.Compiler
Onnxify.TorchSharp -> Onnxify.Compiler
```

All compiler targets, including .NET Standard 2.0, can generate ONNX-backed source and Safetensors sidecars. The .NET Standard build is used by the ModelGenerator analyzer, which packages the compiler and its Safetensors runtime dependencies together.

## Repository

- Source: <https://github.com/gluschenko/onnxify>
