using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Onnxify;
using Onnxify.Compiler;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Onnxify.Compiler.Tests;

public sealed class ActivationCompilerTests
{
    public static IEnumerable<object?[]> Activations =>
    [
        Case("Celu", "torch.nn.functional.celu(input, 1.3f)", "torch.nn.functional.celu", 1.3f),
        Case("Elu", "torch.nn.functional.elu(input, 0.8f)", "torch.nn.functional.elu", 0.8f),
        Case("Gelu", "torch.nn.functional.gelu(input)", "Approximate.tanh", "tanh"),
        Case("HardSigmoid", "torch.nn.functional.hardsigmoid(input)", ".clamp(0.0f, 1.0f)"),
        Case("HardSwish", "torch.nn.functional.hardswish(input)", ".clamp(0.0f, 6.0f)"),
        Case("LeakyRelu", "torch.nn.functional.leaky_relu(input, 0.2f)", "negative_slope:", 0.2f),
        Case("Mish", "torch.nn.functional.mish(input)", ".softplus().tanh()"),
        Case("PRelu", "torch.nn.functional.prelu(input, slope)", "torch.nn.functional.prelu"),
        Case("Selu", "torch.nn.functional.selu(input)", "torch.nn.functional.selu"),
        Case("Sigmoid", "input.sigmoid()", ".sigmoid()"),
        Case("Softplus", "input.softplus()", ".softplus()"),
        Case("Softsign", "torch.nn.functional.softsign(input)", ".abs()"),
        Case("Swish", "torch.nn.functional.silu(input)", ".sigmoid()"),
        Case("Tanh", "input.tanh()", ".tanh()"),
        Case("ThresholdedRelu", "torch.nn.functional.threshold(input, 1.0f, 0.0f)", "torch.nn.functional.threshold", 1f),
    ];

    [Theory]
    [MemberData(nameof(Activations))]
    public void ActivationMappingIsBidirectionalAndMatchesOnnxRuntime(
        string onnxName,
        string torchCall,
        string expectedCSharp,
        object? firstAttribute,
        object? secondAttribute
    )
    {
        // Torch source provenance: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (the activation TorchLibOpInfo entry).
        // Lowering provenance: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/nn.py (the corresponding aten activation converter).
        // Runtime semantics: third_party/onnxruntime/onnxruntime/test/providers/cpu/activation/activation_op_test.cc.
        var model = CreateModel(onnxName, firstAttribute, secondAttribute);
        var onnxTree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));

        var onnxComputationTree = Assert.IsType<CompilerComputationTree>(onnxTree.Value);
        var onnxOperation = Assert.IsType<CompilerOnnxStep>(onnxComputationTree.Operations.Single());
        Assert.Equal(CompilerOperationCapability.Bidirectional, onnxOperation.Descriptor.Capability);
        Assert.Equal(onnxName, onnxOperation.Descriptor.Name);

        var generatedCSharp = Compiler.GenerateSourceCode(onnxComputationTree);
        Assert.True(generatedCSharp.IsSuccess, FormatDiagnostics(generatedCSharp.Diagnostics));
        Assert.Contains(expectedCSharp, generatedCSharp.SourceCode());

        var source = $"return {torchCall};";
        if (onnxName == "PRelu")
        {
            source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, global::TorchSharp.torch.Tensor slope) { "
                + source
                + " }";
        }

        var inputContracts = onnxName == "PRelu"
            ? new[] { CompilerTestSource.Float32("input"), CompilerTestSource.Float32("slope") }
            : new[] { CompilerTestSource.Float32("input") };
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(source, inputContracts));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchComputationTree = Assert.IsType<CompilerComputationTree>(torchTree.Value);
        var torchOperation = Assert.IsType<CompilerOnnxStep>(torchComputationTree.Operations.Single());
        Assert.Equal(onnxOperation.Descriptor, torchOperation.Descriptor);

        var emitted = Compiler.GenerateOnnx(torchComputationTree);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var emittedModel = Assert.IsType<OnnxModel>(emitted.Value);
        var emittedOperations = emittedModel.Graph.Nodes.Select(node => node.OpType).ToArray();
        if (onnxName == "HardSwish")
        {
            Assert.Equal(["CastLike", "CastLike", "CastLike", "Add", "Clip", "Mul", "Div"], emittedOperations);
        }
        else if (onnxName == "Swish")
        {
            Assert.Equal(["Sigmoid", "Mul"], emittedOperations);
        }
        else
        {
            Assert.Equal([onnxName], emittedOperations);
        }

        var inputValues = new[] { -2.25f, -0.5f, 0.25f, 2.5f };
        var slopeValues = new[] { 0.2f };
        using var input = global::TorchSharp.torch.tensor(
            inputValues,
            [4L],
            dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var slope = global::TorchSharp.torch.tensor(
            slopeValues,
            [1L],
            dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eager = EvaluateTorch(onnxName, input, slope, firstAttribute, secondAttribute);
        var expected = eager.data<float>().ToArray();
        using var sourceEager = EvaluateTorch(
            onnxName,
            input,
            slope,
            onnxName == "Gelu" ? null : firstAttribute,
            onnxName == "Gelu" ? null : secondAttribute);
        var sourceExpected = sourceEager.data<float>().ToArray();

        var onnxRoundtripModel = Assert.IsType<OnnxModel>(Compiler.GenerateOnnx(onnxComputationTree).Value);
        AssertRuntimeParity(onnxRoundtripModel, inputValues, slopeValues, onnxName, expected);
        AssertRuntimeParity(emittedModel, inputValues, slopeValues, onnxName, sourceExpected);
    }

    [Fact]
    public void UnsupportedActivationAttributesRemainGenericWithDiagnostics()
    {
        var model = CreateModel("Sigmoid", 0.25f, null);

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Null(imported.Value);
        Assert.Contains(imported.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
    }

    [Theory]
    [InlineData("Celu", "Int32")]
    [InlineData("Celu", "Float16")]
    [InlineData("Celu", "Float64")]
    [InlineData("Elu", "Float16")]
    [InlineData("Elu", "Float64")]
    [InlineData("Gelu", "Float16")]
    [InlineData("Gelu", "Float64")]
    [InlineData("HardSigmoid", "Float16")]
    [InlineData("HardSigmoid", "Float64")]
    [InlineData("Mish", "Float16")]
    [InlineData("Mish", "Float64")]
    [InlineData("PRelu", "Float16")]
    [InlineData("LeakyRelu", "Float64")]
    [InlineData("PRelu", "Float64")]
    [InlineData("Sigmoid", "Float16")]
    [InlineData("Selu", "Float16")]
    [InlineData("Selu", "Float64")]
    [InlineData("Softplus", "Float16")]
    [InlineData("Softplus", "Float64")]
    [InlineData("Softsign", "Float16")]
    [InlineData("Softsign", "Float64")]
    [InlineData("Swish", "Float16")]
    [InlineData("Tanh", "Float16")]
    [InlineData("ThresholdedRelu", "Float16")]
    [InlineData("ThresholdedRelu", "Float64")]
    [InlineData("HardSwish", "Int32")]
    public void ActivationImportRejectsTypesOutsideCpuAndTorchLibIntersection(string opType, string elementTypeName)
    {
        var model = CreateModel(opType, null, null, elementTypeName);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("intersection does not include this type", StringComparison.Ordinal));
    }

    [Fact]
    public void ActivationRejectsMismatchedOutputElementType()
    {
        var imported = Compiler.CreateTreeFromOnnx(CreateModel("Relu", null, null, "Float32", "Int32"));

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type must match its input type", StringComparison.Ordinal));
    }

    [Fact]
    public void Relu6RejectsMismatchedOutputElementType()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(dimensions));
        model.Graph.AddNode(new OnnxNode(
            "relu6",
            "Relu6",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("LeakyRelu", 0.01f)]
    [InlineData("Relu", null)]
    [InlineData("HardSwish", null)]
    public void ActivationImportAcceptsFloat16ForRegisteredCpuKernels(string opType, float? alpha)
    {
        var model = CreateModel(opType, alpha, null, "Float16");

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.True(result.IsSuccess, FormatDiagnostics(result.Diagnostics));
    }

    [Theory]
    [InlineData("Sigmoid")]
    [InlineData("Tanh")]
    [InlineData("Swish")]
    [InlineData("HardSwish")]
    public void Float64SupportedActivationsMatchGeneratedTorchSharpAndOnnxRuntime(string opType)
    {
        var inputValues = new[] { -10d, -0.5d, 0.5d, 10d };
        var model = CreateModel(opType, null, null, "Float64");
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var generatedValues = ExecuteGeneratedFloat64Unary(generated, inputValues);
        var runtimeValues = ExecuteOnnxFloat64Unary(emitted.Value!, inputValues, disableGraphOptimization: opType == "Swish");
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = opType switch
        {
            "Sigmoid" => eagerInput.sigmoid(),
            "Swish" => eagerInput * eagerInput.sigmoid(),
            "HardSwish" => eagerInput * (eagerInput + 3f).clamp(0f, 6f) / 6f,
            _ => eagerInput.tanh(),
        };
        var expected = eagerOutput.data<double>().ToArray();
        AssertClose(expected, generatedValues, 1e-12);
        AssertClose(expected, runtimeValues, 1e-12);
    }

    [Fact]
    public void HardSwishFloat16DecompositionMatchesTorchSharpAndOnnxRuntime()
    {
        var inputValues = new[] { -10f, -0f, 6f, 10f };
        var imported = Compiler.CreateTreeFromOnnx(CreateModel("HardSwish", null, null, "Float16"));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = eagerInput * (eagerInput + 3f).clamp(0f, 6f) / 6f;
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        var modelPath = Path.Combine(Path.GetTempPath(), $"onnxify-hard-swish-half-{Guid.NewGuid():N}.onnx");
        try
        {
            emitted.Value!.Save(modelPath, overwrite: true);
            using var session = new InferenceSession(modelPath);
            var input = inputValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var output = new global::Microsoft.ML.OnnxRuntime.Float16[inputValues.Length];
            using var inputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, input, TensorElementType.Float16, [input.Length], input.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, output, TensorElementType.Float16, [output.Length], output.Length * sizeof(ushort));
            session.Run(["input"], [inputBuffer], ["output"], [outputBuffer]);
            var actual = output.Select(static value => (float)value).ToArray();
            Assert.Equal(expected.Length, actual.Length);
            for (var index = 0; index < expected.Length; index++)
            {
                Assert.InRange(Math.Abs(expected[index] - actual[index]), 0f, 2e-3f);
            }
        }
        finally
        {
            if (File.Exists(modelPath))
            {
                File.Delete(modelPath);
            }
        }
    }

    [Fact]
    public void LeakyReluFloat16ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var inputValues = new Half[] { (Half)(-10f), (Half)(-0.5f), (Half)0f, (Half)2.5f };
        var model = CreateModel("LeakyRelu", 0.2f, null, "Float16");
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(
            inputValues.Select(static value => (float)value).ToArray(), [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.nn.functional.leaky_relu(eagerInput, negative_slope: 0.2f);
        var expected = eagerOutput.data<Half>().ToArray();
        Assert.Equal(expected, ExecuteGeneratedTypedUnary(
            generated,
            inputValues,
            emitted.Value!,
            static (values, shape) => global::TorchSharp.torch.tensor(
                values.Select(static value => (float)value).ToArray(), shape, dtype: global::TorchSharp.torch.ScalarType.Float16),
            static tensor => tensor.data<Half>().ToArray()));

        var modelPath = Path.Combine(Path.GetTempPath(), $"onnxify-leaky-relu-half-{Guid.NewGuid():N}.onnx");
        try
        {
            emitted.Value!.Save(modelPath, overwrite: true);
            using var session = new InferenceSession(modelPath);
            var input = inputValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)(float)value).ToArray();
            var output = new global::Microsoft.ML.OnnxRuntime.Float16[inputValues.Length];
            using var inputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, input, TensorElementType.Float16, [input.Length], input.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, output, TensorElementType.Float16, [output.Length], output.Length * sizeof(ushort));
            session.Run(["input"], [inputBuffer], ["output"], [outputBuffer]);
            Assert.Equal(expected, output.Select(static value => (Half)(float)value).ToArray());
        }
        finally
        {
            if (File.Exists(modelPath))
            {
                File.Delete(modelPath);
            }
        }
    }

    [Fact]
    public void UpstreamRelu6DecompositionImportsAndExecutesAcrossCompilerPaths()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(shape));
        var reluOutput = model.Graph.AddValue("relu_output", OnnxTensorType.Create<float>(shape));
        var castSixOutput = model.Graph.AddValue("six_float", OnnxTensorType.Create<float>([]));
        var six = model.Graph.AddTensor("six", [], [6L]);
        model.Graph.AddNode(new Onnxify.Relu("relu", new Onnxify.ReluInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            Y = reluOutput,
        }));
        model.Graph.AddNode(new Onnxify.CastLike("cast_six", new Onnxify.CastLikeInputOutputOptions
        {
            Input = six,
            TargetType = input,
            Output = castSixOutput,
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.Min("min", new Onnxify.MinInputOutputOptions
        {
            Data0 = [new OnnxEdge(reluOutput.Name), new OnnxEdge(castSixOutput.Name)],
            OutputMin = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Relu6", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "Relu", "Min"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var inputValues = new[] { -2f, 0f, 6f, 9f };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = global::TorchSharp.torch.nn.functional.relu6(eagerInput);
        var expected = eagerOutput.data<float>().ToArray();
        Assert.Equal(expected, ExecuteOnnxFloat32Unary(emitted.Value!, inputValues));
        Assert.Equal(expected, ExecuteGeneratedFloat32Unary(generated, inputValues, emitted.Value!));
    }

    [Theory]
    [InlineData("Float64")]
    [InlineData("Int8")]
    [InlineData("Int32")]
    public void Relu6CompositeMatchesGeneratedTorchSharpAndOnnxRuntimeForEachSupportedType(string elementTypeName)
    {
        if (elementTypeName == "Float64")
        {
            AssertRelu6Type(
                new[] { -2d, -0d, 3d, 6d, 9d },
                static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Float64),
                static tensor => tensor.data<double>().ToArray());
        }
        else if (elementTypeName == "Int8")
        {
            AssertRelu6Type(
                new sbyte[] { -2, 0, 3, 6, 9 },
                static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
                static tensor => tensor.data<sbyte>().ToArray());
        }
        else
        {
            AssertRelu6Type(
                new[] { -2, 0, 3, 6, 9 },
                static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int32),
                static tensor => tensor.data<int>().ToArray());
        }
    }

    [Fact]
    public void Relu6CompositeMatchesGeneratedTorchSharpAndOnnxRuntimeForFloat16()
    {
        var model = CreateRelu6CompositeModel(OnnxTensorType.Create<Half>([5]));
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var values = new Half[] { (Half)(-2f), (Half)0f, (Half)3f, (Half)6f, (Half)9f };
        using var eagerInput = global::TorchSharp.torch.tensor(values.Select(static value => (float)value).ToArray(), [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.nn.functional.relu6(eagerInput);
        var expected = eagerOutput.data<Half>().ToArray();
        Assert.Equal(expected, ExecuteGeneratedTypedUnary(generated, values, emitted.Value!,
            static (items, shape) => global::TorchSharp.torch.tensor(items.Select(static value => (float)value).ToArray(), shape, dtype: global::TorchSharp.torch.ScalarType.Float16),
            static tensor => tensor.data<Half>().ToArray()));

        var path = Path.Combine(Path.GetTempPath(), $"onnxify-relu6-float16-{Guid.NewGuid():N}.onnx");
        try
        {
            emitted.Value!.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var input = values.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)(float)value).ToArray();
            var output = new global::Microsoft.ML.OnnxRuntime.Float16[values.Length];
            using var inputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, input, TensorElementType.Float16, [input.Length], input.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, output, TensorElementType.Float16, [output.Length], output.Length * sizeof(ushort));
            session.Run(["input"], [inputBuffer], ["output"], [outputBuffer]);
            Assert.Equal(expected, output.Select(static value => (Half)(float)value).ToArray());
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Theory]
    [InlineData("Int16")]
    [InlineData("Int64")]
    [InlineData("UInt8")]
    [InlineData("Boolean")]
    public void Relu6CompositeRejectsTypesOutsideCpuAndTorchLibIntersection(string elementTypeName)
    {
        var type = elementTypeName switch
        {
            "Int16" => OnnxTensorType.Create<short>([1]),
            "Int64" => OnnxTensorType.Create<long>([1]),
            "UInt8" => OnnxTensorType.Create<byte>([1]),
            "Boolean" => OnnxTensorType.Create<bool>([1]),
            _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName)),
        };
        var result = Compiler.CreateTreeFromOnnx(CreateRelu6CompositeModel(type));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains(elementTypeName, StringComparison.Ordinal)
            && diagnostic.Message.Contains("unsupported", StringComparison.OrdinalIgnoreCase));
    }

    private static OnnxModel CreateModel(
        string opType,
        object? firstAttribute,
        object? secondAttribute,
        string elementTypeName = "Float32",
        string? outputElementTypeName = null)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var inputType = elementTypeName switch
        {
            "Float16" => OnnxTensorType.Create<Half>([4]),
            "Float32" => OnnxTensorType.Create<float>([4]),
            "Float64" => OnnxTensorType.Create<double>([4]),
            "Int32" => OnnxTensorType.Create<int>([4]),
            "UInt8" => OnnxTensorType.Create<byte>([4]),
            _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName), elementTypeName, "Unsupported activation test fixture type."),
        };
        var input = model.Graph.AddInput("input", inputType);
        var outputType = outputElementTypeName switch
        {
            null => inputType,
            "Float16" => OnnxTensorType.Create<Half>([4]),
            "Float32" => OnnxTensorType.Create<float>([4]),
            "Float64" => OnnxTensorType.Create<double>([4]),
            "Int32" => OnnxTensorType.Create<int>([4]),
            "UInt8" => OnnxTensorType.Create<byte>([4]),
            _ => throw new ArgumentOutOfRangeException(nameof(outputElementTypeName), outputElementTypeName, "Unsupported activation test output type."),
        };
        var output = model.Graph.AddOutput("output", outputType);
        var inputs = new List<IOnnxGraphEdge> { input };
        if (opType == "PRelu")
        {
            var slopeType = elementTypeName switch
            {
                "Float16" => OnnxTensorType.Create<Half>([1]),
                "Float32" => OnnxTensorType.Create<float>([1]),
                "Float64" => OnnxTensorType.Create<double>([1]),
                _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName), elementTypeName, "Unsupported PRelu fixture type."),
            };
            var slope = model.Graph.AddInput("slope", slopeType);
            inputs.Add(slope);
        }

        var attributes = new List<OnnxAttribute>();
        AddFloatAttribute(attributes, "alpha", firstAttribute);
        AddFloatAttribute(attributes, "beta", secondAttribute);
        if (opType == "Gelu" && firstAttribute is string approximate)
        {
            attributes.Add(new OnnxAttribute<string>("approximate", approximate));
        }

        model.Graph.AddNode(
            name: "activation",
            opType: opType,
            domain: string.Empty,
            docString: string.Empty,
            inputs: inputs,
            outputs: [output],
            attributes: attributes);
        return model;
    }

    private static void AddFloatAttribute(List<OnnxAttribute> attributes, string name, object? value)
    {
        if (value is float floatValue)
        {
            attributes.Add(new OnnxAttribute<float>(name, floatValue));
        }
    }

    private static global::TorchSharp.torch.Tensor EvaluateTorch(
        string name,
        global::TorchSharp.torch.Tensor input,
        global::TorchSharp.torch.Tensor slope,
        object? firstAttribute,
        object? secondAttribute
    )
    {
        var alpha = firstAttribute is float alphaValue ? alphaValue : name switch
        {
            "HardSigmoid" => 0.2f,
            "LeakyRelu" => 0.01f,
            "Selu" => 1.6732632f,
            "Swish" => 1f,
            "ThresholdedRelu" => 1f,
            _ => 1f,
        };
        var beta = secondAttribute is float betaValue ? betaValue : 0.5f;
        return name switch
        {
            "Celu" => global::TorchSharp.torch.nn.functional.celu(input, alpha: alpha),
            "Elu" => global::TorchSharp.torch.nn.functional.elu(input, alpha: alpha),
            "Gelu" => global::TorchSharp.torch.nn.functional.gelu(
                input,
                approximate: (string?)firstAttribute == "tanh"
                    ? global::TorchSharp.Modules.GELU.Approximate.tanh
                    : global::TorchSharp.Modules.GELU.Approximate.none),
            "HardSigmoid" => (input * alpha + beta).clamp(0f, 1f),
            "HardSwish" => input * (input + 3f).clamp(0f, 6f) / 6f,
            "LeakyRelu" => global::TorchSharp.torch.nn.functional.leaky_relu(input, negative_slope: alpha),
            "Mish" => input * input.softplus().tanh(),
            "PRelu" => global::TorchSharp.torch.nn.functional.prelu(input, slope),
            "Selu" => global::TorchSharp.torch.nn.functional.selu(input),
            "Sigmoid" => input.sigmoid(),
            "Softplus" => input.softplus(),
            "Softsign" => input / (1f + input.abs()),
            "Swish" => input * input.sigmoid(),
            "Tanh" => input.tanh(),
            "ThresholdedRelu" => global::TorchSharp.torch.nn.functional.threshold(input, alpha, 0f),
            _ => throw new NotSupportedException($"No TorchSharp reference for '{name}'."),
        };
    }

    private static void AssertRuntimeParity(
        OnnxModel model,
        float[] inputValues,
        float[] slopeValues,
        string opType,
        float[] expected
    )
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-activation-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(inputValues, [4])),
            };
            if (opType == "PRelu")
            {
                inputs.Add(NamedOnnxValue.CreateFromTensor("slope", new DenseTensor<float>(slopeValues, [1])));
            }

            using var results = session.Run(inputs);
            var actual = results.Single().AsTensor<float>().ToArray();
            Assert.Equal(expected.Length, actual.Length);
            for (var index = 0; index < expected.Length; index++)
            {
                Assert.InRange(Math.Abs(expected[index] - actual[index]), 0f, 2e-5f);
            }
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static double[] ExecuteGeneratedFloat64Unary(CompilerResult<IFile[]> generated, double[] inputValues)
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float64Activation{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "float64_activation");
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<double>().ToArray();
    }

    private static float[] ExecuteGeneratedFloat32Unary(CompilerResult<IFile[]> generated, float[] inputValues, OnnxModel weights)
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float32Activation{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "float32_activation", weights);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<float>().ToArray();
    }

    private static void AssertRelu6Type<T>(
        T[] inputValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTensor)
        where T : unmanaged
    {
        var model = CreateRelu6CompositeModel(OnnxTensorType.Create<T>([inputValues.Length]));
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = createTensor(inputValues, [inputValues.Length]);
        using var eagerOutput = global::TorchSharp.torch.nn.functional.relu6(eagerInput);
        var expected = readTensor(eagerOutput);
        Assert.Equal(expected, ExecuteOnnxTypedUnary(emitted.Value!, inputValues));
        Assert.Equal(expected, ExecuteGeneratedTypedUnary(generated, inputValues, emitted.Value!, createTensor, readTensor));
    }

    private static OnnxModel CreateRelu6CompositeModel(OnnxTensorType type)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", type);
        var output = model.Graph.AddOutput("output", type);
        model.Graph.AddNode(new OnnxNode(
            "relu6",
            "Relu6",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            []));
        return model;
    }

    private static T[] ExecuteOnnxTypedUnary<T>(OnnxModel model, T[] inputValues)
        where T : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-relu6-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<T>(inputValues, [inputValues.Length])),
            ]);
            return results.Single().AsTensor<T>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static T[] ExecuteGeneratedTypedUnary<T>(
        CompilerResult<IFile[]> generated,
        T[] inputValues,
        OnnxModel weights,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTensor)
        where T : unmanaged
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.RelU6Typed{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "relu6_typed", weights);
        using var input = createTensor(inputValues, [inputValues.Length]);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return readTensor(output);
    }

    private static float[] ExecuteOnnxFloat32Unary(OnnxModel model, float[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-float32-activation-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(inputValues, [inputValues.Length])),
            ]);
            return results.Single().AsTensor<float>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static double[] ExecuteOnnxFloat64Unary(OnnxModel model, double[] inputValues, bool disableGraphOptimization = false)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-float64-activation-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var options = new SessionOptions();
            if (disableGraphOptimization)
            {
                // ONNX Runtime's QuickGelu fusion rewrites Float64 Swish into a Float32-only kernel.
                options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;
            }

            using var session = new InferenceSession(path, options);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<double>(inputValues, [inputValues.Length])),
            ]);
            return results.Single().AsTensor<double>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static IEnumerable<MetadataReference> CompilationReferences()
    {
        var paths = (string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES");
        if (!string.IsNullOrWhiteSpace(paths))
        {
            foreach (var path in paths.Split(Path.PathSeparator))
            {
                yield return MetadataReference.CreateFromFile(path);
            }
        }

        yield return MetadataReference.CreateFromFile(typeof(global::TorchSharp.torch.Tensor).Assembly.Location);
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            Assert.InRange(Math.Abs(expected[index] - actual[index]), 0d, tolerance);
        }
    }

    private static string FormatDiagnostics(IReadOnlyList<CompilerDiagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(diagnostic => $"{diagnostic.Code}: {diagnostic.Message}"));

    private static object?[] Case(
        string onnxName,
        string torchCall,
        string expectedCSharp,
        object? firstAttribute = null,
        object? secondAttribute = null
    ) => [onnxName, torchCall, expectedCSharp, firstAttribute, secondAttribute];
}
