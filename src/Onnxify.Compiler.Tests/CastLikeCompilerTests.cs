using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Onnxify;
using Onnxify.Compiler;

namespace Onnxify.Compiler.Tests;

public sealed class CastLikeCompilerTests
{
    [Fact]
    public void TypeAsRoundTripsThroughOnnxRuntimeAndGeneratedTorchSharp()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_type_as.
        // Runtime: ONNX CastLike, opset 25. This pair exercises float-to-int conversion and target-tensor typing.
        const string source = """
            public global::TorchSharp.torch.Tensor forward(
                global::TorchSharp.torch.Tensor input,
                global::TorchSharp.torch.Tensor target)
            {
                return input.type_as(target);
            }
            """;

        var sourceTree = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));
        Assert.True(sourceTree.IsSuccess, FormatDiagnostics(sourceTree.Diagnostics));
        var sourceStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(sourceTree.Value!.Operations));
        Assert.Equal("CastLike", sourceStep.Node.OpType);
        var sourceEmitted = Compiler.GenerateOnnx(sourceTree.Value);
        Assert.True(sourceEmitted.IsSuccess, FormatDiagnostics(sourceEmitted.Diagnostics));
        Assert.Equal("CastLike", Assert.Single(sourceEmitted.Value!.Graph.Nodes).OpType);

        var model = CreateModel();
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var importedStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("CastLike", importedStep.Node.OpType);

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal("CastLike", Assert.Single(emitted.Value!.Graph.Nodes).OpType);

        var generated = Compiler.GenerateSourceCode(imported.Value, new CompilerCSharpGenerationOptions
        {
            Namespace = "Onnxify.GeneratedCastLike",
            ClassName = "GeneratedCastLikeModule",
            ModuleName = "GeneratedCastLikeModule",
        });
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));

        var inputValues = new[] { -2.8f, -0.2f, 1.9f, 3f };
        var targetValues = new long[4];
        var runtimeValues = ExecuteOnnx(emitted.Value!, inputValues, targetValues);
        Assert.Equal(new long[] { -2, 0, 1, 3 }, runtimeValues);
        Assert.Equal(runtimeValues, ExecuteGenerated(generated.SourceCode(), inputValues, targetValues));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerTarget = global::TorchSharp.torch.tensor(targetValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerOutput = eagerInput.type_as(eagerTarget);
        Assert.Equal(runtimeValues, eagerOutput.data<long>().ToArray());
    }

    [Fact]
    public void CastLikeRejectsNonDefaultRoundMode()
    {
        var imported = Compiler.CreateTreeFromOnnx(CreateModel(roundMode: "down"));

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, static diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("round_mode='up'", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Float32")]
    [InlineData("UInt8")]
    [InlineData("Int8")]
    [InlineData("Int16")]
    [InlineData("Int32")]
    [InlineData("Int64")]
    [InlineData("Boolean")]
    [InlineData("Float16")]
    [InlineData("Float64")]
    [InlineData("BFloat16")]
    public void CastLikeAcceptsTorchSharpRepresentableTargetTypes(string targetElementType)
    {
        var imported = Compiler.CreateTreeFromOnnx(CreateModel(targetElementType));

        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("CastLike", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Node.OpType);
    }

    [Theory]
    [InlineData("Float32")]
    [InlineData("UInt8")]
    [InlineData("Int8")]
    [InlineData("Int16")]
    [InlineData("Int32")]
    [InlineData("Int64")]
    [InlineData("Boolean")]
    [InlineData("Float16")]
    [InlineData("Float64")]
    [InlineData("BFloat16")]
    public void CastLikeTargetDtypesMatchOnnxRuntimeAndTorchSharp(string targetElementType)
    {
        // ONNX Runtime backend cases: third_party/onnxruntime/cmake/external/onnx/onnx/backend/test/case/node/castlike.py (CastLike.export).
        var model = CreateModel(targetElementType, castOutputToFloat64: true);
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "Cast"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        var generated = Compiler.GenerateSourceCode(imported.Value!, new CompilerCSharpGenerationOptions
        {
            Namespace = "Onnxify.GeneratedCastLike",
            ClassName = "GeneratedCastLikeModule",
            ModuleName = "GeneratedCastLikeModule",
        });
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));

        var inputValues = new[] { -2.8f, -0.2f, 1.9f, 3f };
        var expected = ExecuteEagerAsDouble(inputValues, targetElementType);
        Assert.Equal(expected, ExecuteOnnxAsDouble(emitted.Value!, inputValues, targetElementType));
        Assert.Equal(expected, ExecuteGeneratedAsDouble(generated.SourceCode(), inputValues, targetElementType));
    }

    private static OnnxModel CreateModel(
        string targetElementType = "Int64",
        string? roundMode = "up",
        bool castOutputToFloat64 = false)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var targetTensorType = CreateTensorType(targetElementType, shape);
        var target = model.Graph.AddInput("target", targetTensorType);
        var castOutput = castOutputToFloat64
            ? model.Graph.AddValue("casted", targetTensorType)
            : model.Graph.AddOutput("output", targetTensorType);
        model.Graph.AddNode(new Onnxify.CastLike(
            "cast_like",
            new CastLikeInputOutputOptions
            {
                Input = new OnnxEdge(input.Name),
                TargetType = new OnnxEdge(target.Name),
                Output = new OnnxEdge(castOutput.Name),
                RoundMode = roundMode,
                Saturate = 1,
            }));
        if (castOutputToFloat64)
        {
            var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
            model.Graph.AddNode(new Onnxify.Cast(
                "cast_output",
                new CastInputOutputOptions
                {
                    Input = new OnnxEdge(castOutput.Name),
                    RoundMode = null,
                    Saturate = null,
                    To = 11,
                    Output = new OnnxEdge(output.Name),
                }));
        }

        return model;
    }

    private static OnnxTensorType CreateTensorType(string elementType, OnnxDimension[] shape) => elementType switch
    {
        "Float32" => OnnxTensorType.Create<float>(shape),
        "UInt8" => OnnxTensorType.Create<byte>(shape),
        "Int8" => OnnxTensorType.Create<sbyte>(shape),
        "Int16" => OnnxTensorType.Create<short>(shape),
        "Int32" => OnnxTensorType.Create<int>(shape),
        "Int64" => OnnxTensorType.Create<long>(shape),
        "Boolean" => OnnxTensorType.Create<bool>(shape),
        "Float16" => OnnxTensorType.Create<Half>(shape),
        "Float64" => OnnxTensorType.Create<double>(shape),
        "BFloat16" => OnnxTensorType.Create<Onnxify.Data.Numerics.BFloat16>(shape),
        _ => throw new ArgumentOutOfRangeException(nameof(elementType), elementType, "Unsupported CastLike test type."),
    };

    private static long[] ExecuteOnnx(OnnxModel model, float[] inputValues, long[] targetValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-castlike-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(inputValues, [4])),
                NamedOnnxValue.CreateFromTensor("target", new DenseTensor<long>(targetValues, [4])),
            ]);
            return outputs.Single().AsTensor<long>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static long[] ExecuteGenerated(string source, float[] inputValues, long[] targetValues)
    {
        var assemblyName = $"Onnxify.GeneratedCastLike{Guid.NewGuid():N}";
        var syntaxTree = CSharpSyntaxTree.ParseText(source);
        var references = ((string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES"))!
            .Split(Path.PathSeparator)
            .Select(static path => MetadataReference.CreateFromFile(path))
            .Append(MetadataReference.CreateFromFile(typeof(global::TorchSharp.torch).Assembly.Location));
        var compilation = CSharpCompilation.Create(
            assemblyName,
            [syntaxTree],
            references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var result = compilation.Emit(assemblyBytes);
        Assert.True(result.Success, string.Join(Environment.NewLine,
            result.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));

        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name == "GeneratedCastLikeModule");
        using var module = (IDisposable)Activator.CreateInstance(moduleType, "cast-like-test")!;
        using var input = global::TorchSharp.torch.tensor(inputValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var target = global::TorchSharp.torch.tensor(targetValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input, target])!;
        return output.data<long>().ToArray();
    }

    private static double[] ExecuteOnnxAsDouble(OnnxModel model, float[] inputValues, string targetElementType)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-castlike-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            if (targetElementType == "BFloat16")
            {
                var inputPin = System.Runtime.InteropServices.GCHandle.Alloc(inputValues, System.Runtime.InteropServices.GCHandleType.Pinned);
                var targetPin = System.Runtime.InteropServices.GCHandle.Alloc(new ushort[inputValues.Length], System.Runtime.InteropServices.GCHandleType.Pinned);
                try
                {
                    using var inputValue = OrtValue.CreateTensorValueWithData(
                        OrtMemoryInfo.DefaultInstance,
                        TensorElementType.Float,
                        [inputValues.Length],
                        inputPin.AddrOfPinnedObject(),
                        inputValues.Length * sizeof(float));
                    using var targetValue = OrtValue.CreateTensorValueWithData(
                        OrtMemoryInfo.DefaultInstance,
                        TensorElementType.BFloat16,
                        [inputValues.Length],
                        targetPin.AddrOfPinnedObject(),
                        inputValues.Length * sizeof(ushort));
                    using var runOptions = new RunOptions();
                    using var ortOutputs = session.Run(runOptions, ["input", "target"], [inputValue, targetValue], ["output"]);
                    return ortOutputs.Single().GetTensorDataAsSpan<double>().ToArray();
                }
                finally
                {
                    inputPin.Free();
                    targetPin.Free();
                }
            }

            using var outputs = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(inputValues, [inputValues.Length])),
                CreateOnnxTargetInput(targetElementType),
            ]);
            return outputs.Single().AsTensor<double>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static NamedOnnxValue CreateOnnxTargetInput(string elementType)
    {
        const int length = 4;
        return elementType switch
        {
            "Float32" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<float>(new float[length], [length])),
            "UInt8" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<byte>(new byte[length], [length])),
            "Int8" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<sbyte>(new sbyte[length], [length])),
            "Int16" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<short>(new short[length], [length])),
            "Int32" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<int>(new int[length], [length])),
            "Int64" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<long>(new long[length], [length])),
            "Boolean" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<bool>(new bool[length], [length])),
            "Float16" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<global::Microsoft.ML.OnnxRuntime.Float16>(new global::Microsoft.ML.OnnxRuntime.Float16[length], [length])),
            "Float64" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<double>(new double[length], [length])),
            "BFloat16" => NamedOnnxValue.CreateFromTensor("target", new DenseTensor<Onnxify.Data.Numerics.BFloat16>(new Onnxify.Data.Numerics.BFloat16[length], [length])),
            _ => throw new ArgumentOutOfRangeException(nameof(elementType), elementType, "Unsupported CastLike test type."),
        };
    }

    private static double[] ExecuteEagerAsDouble(float[] inputValues, string targetElementType)
    {
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var target = global::TorchSharp.torch.zeros([inputValues.Length], dtype: GetTorchScalarType(targetElementType));
        using var castLike = input.type_as(target);
        using var output = castLike.to_type(global::TorchSharp.torch.ScalarType.Float64);
        return output.data<double>().ToArray();
    }

    private static double[] ExecuteGeneratedAsDouble(string source, float[] inputValues, string targetElementType)
    {
        var assemblyName = $"Onnxify.GeneratedCastLike{Guid.NewGuid():N}";
        var syntaxTree = CSharpSyntaxTree.ParseText(source);
        var references = ((string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES"))!
            .Split(Path.PathSeparator)
            .Select(static path => MetadataReference.CreateFromFile(path))
            .Append(MetadataReference.CreateFromFile(typeof(global::TorchSharp.torch).Assembly.Location));
        var compilation = CSharpCompilation.Create(
            assemblyName,
            [syntaxTree],
            references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var result = compilation.Emit(assemblyBytes);
        Assert.True(result.Success, string.Join(Environment.NewLine,
            result.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));

        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name == "GeneratedCastLikeModule");
        using var module = (IDisposable)Activator.CreateInstance(moduleType, "cast-like-dtype-test")!;
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var target = global::TorchSharp.torch.zeros([inputValues.Length], dtype: GetTorchScalarType(targetElementType));
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input, target])!;
        return output.data<double>().ToArray();
    }

    private static global::TorchSharp.torch.ScalarType GetTorchScalarType(string elementType) => elementType switch
    {
        "Float32" => global::TorchSharp.torch.ScalarType.Float32,
        "UInt8" => global::TorchSharp.torch.ScalarType.Byte,
        "Int8" => global::TorchSharp.torch.ScalarType.Int8,
        "Int16" => global::TorchSharp.torch.ScalarType.Int16,
        "Int32" => global::TorchSharp.torch.ScalarType.Int32,
        "Int64" => global::TorchSharp.torch.ScalarType.Int64,
        "Boolean" => global::TorchSharp.torch.ScalarType.Bool,
        "Float16" => global::TorchSharp.torch.ScalarType.Float16,
        "Float64" => global::TorchSharp.torch.ScalarType.Float64,
        "BFloat16" => global::TorchSharp.torch.ScalarType.BFloat16,
        _ => throw new ArgumentOutOfRangeException(nameof(elementType), elementType, "Unsupported TorchSharp test type."),
    };

    private static string FormatDiagnostics(IEnumerable<CompilerDiagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.Message));
}
