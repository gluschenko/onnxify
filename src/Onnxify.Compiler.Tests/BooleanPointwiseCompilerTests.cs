using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Onnxify;
using Onnxify.Compiler;

namespace Onnxify.Compiler.Tests;

public sealed class BooleanPointwiseCompilerTests
{
    public static IEnumerable<object[]> FloatUnaryDtypeCases =>
        from opType in new[]
        {
            "Acosh", "Acos", "Asinh", "Asin", "Atanh", "Atan", "Ceil", "Cosh", "Cos",
            "Exp", "Floor", "Log", "Reciprocal", "Sinh", "Sin", "Sqrt", "Tan",
        }
        let float64Supported = opType is "Ceil" or "Exp" or "Floor" or "Log" or "Reciprocal" or "Sin" or "Sqrt"
        from dtypeCase in new[]
        {
            (Name: "Float32", Supported: true),
            (Name: "Float64", Supported: float64Supported),
            (Name: "Float16", Supported: false),
            (Name: "Int32", Supported: false),
        }
        select new object[] { opType, dtypeCase.Name, dtypeCase.Supported };

    public static IEnumerable<object[]> FloatUnaryFloat64RuntimeCases =>
        from opType in new[]
        {
            "Ceil", "Exp", "Floor", "Log", "Reciprocal", "Sin", "Sqrt",
        }
        select new object[] { opType };

    public static IEnumerable<object[]> FloatUnaryFloat32RuntimeCases =>
        from opType in new[]
        {
            "Acosh", "Acos", "Asinh", "Asin", "Atanh", "Atan", "Ceil", "Cosh", "Cos",
            "Exp", "Floor", "Log", "Reciprocal", "Sinh", "Sin", "Sqrt", "Tan",
        }
        select new object[] { opType };

    public static IEnumerable<object[]> ComparisonDtypeCases =>
        from opType in new[] { "Equal", "NotEqual", "Greater", "GreaterOrEqual", "Less", "LessOrEqual" }
        from elementTypeName in new[]
        {
            "Float32", "Float64", "Int8", "Int16", "Int32", "Int64", "UInt8", "Boolean",
            "Float16", "BFloat16", "UInt16", "UInt32", "UInt64",
        }
        let supported = elementTypeName switch
        {
            "Float32" or "Float64" or "Int8" or "Int16" or "Int32" or "Int64" => true,
            "UInt8" => opType != "NotEqual",
            "Boolean" => opType == "Equal",
            _ => false,
        }
        select new object[] { opType, elementTypeName, supported };

    public static IEnumerable<object[]> ComparisonCases =>
    [
        ["Equal", "eq", (Func<float, float, bool>)((left, right) => left == right)],
        ["NotEqual", "ne", (Func<float, float, bool>)((left, right) => left != right)],
        ["Greater", "gt", (Func<float, float, bool>)((left, right) => left > right)],
        ["GreaterOrEqual", "ge", (Func<float, float, bool>)((left, right) => left >= right)],
        ["Less", "lt", (Func<float, float, bool>)((left, right) => left < right)],
        ["LessOrEqual", "le", (Func<float, float, bool>)((left, right) => left <= right)],
    ];

    public static IEnumerable<object[]> NumericComparisonRuntimeCases =>
        from opType in new[] { "Equal", "NotEqual", "Greater", "GreaterOrEqual", "Less", "LessOrEqual" }
        from elementTypeName in new[] { "Float64", "Int8", "Int16", "Int64" }
        select new object[] { opType, elementTypeName };

    public static IEnumerable<object[]> AbsNegRuntimeCases =>
        from opType in new[] { "Abs", "Neg" }
        from elementTypeName in new[] { "Float32", "Float64", "Int8", "Int16", "Int32", "Int64", "UInt8" }
        where opType != "Neg" || elementTypeName != "UInt8"
        select new object[] { opType, elementTypeName };

    public static IEnumerable<object[]> SignIntegerRuntimeCases =>
        from elementTypeName in new[] { "Int8", "Int16", "Int32", "Int64", "UInt8" }
        select new object[] { elementTypeName };

    public static IEnumerable<object[]> LogicalCases =>
    [
        ["And", "logical_and", (Func<bool, bool, bool>)((left, right) => left && right)],
        ["Or", "logical_or", (Func<bool, bool, bool>)((left, right) => left || right)],
        ["Xor", "logical_xor", (Func<bool, bool, bool>)((left, right) => left ^ right)],
    ];

    [Theory]
    [MemberData(nameof(ComparisonCases))]
    public void ComparisonMappingsAreBidirectionalAndMatchOnnxRuntime(
        string onnxName,
        string torchName,
        Func<float, float, bool> comparison
    )
    {
        // Torch converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (eq, ne, ge, gt, le, lt), exercised by ops_test.py::test_output_match_opinfo_. aten_ne is exactly Not(Equal).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Equal_float, Equal_multidirectional_broadcastAB, Not, Greater_9_float, GreaterOrEqual_12_float, Less, LessOrEqual).
        var leftValues = new[] { 1f, 4f, 3f, 5f, 2f, 6f };
        var rightValues = new[] { 1f, 3f, 7f };
        var expected = Broadcast(leftValues, rightValues, comparison);
        var model = CreateModel(onnxName, isLogical: false);

        var onnxTree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var onnxStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(onnxTree.Value!.Operations));
        Assert.Equal(onnxName, onnxStep.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, onnxStep.Descriptor.Capability);

        var generatedSource = Compiler.GenerateSourceCode(onnxTree.Value);
        Assert.True(generatedSource.IsSuccess, FormatDiagnostics(generatedSource.Diagnostics));
        Assert.True(expected.SequenceEqual(ExecuteGeneratedModule(generatedSource, leftValues, rightValues)));

        var torchSource = CreateTorchSource(torchName);
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            torchSource,
            CompilerTestSource.Float32("left"),
            CompilerTestSource.Float32("right")));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations));
        Assert.Equal(onnxStep.Descriptor, torchStep.Descriptor);

        var emittedModel = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emittedModel.IsSuccess, FormatDiagnostics(emittedModel.Diagnostics));
        if (onnxName == "NotEqual")
        {
            Assert.Equal(["Equal", "Not"], emittedModel.Value!.Graph.Nodes.Select(static node => node.OpType));
        }
        else
        {
            Assert.Equal(onnxName, Assert.Single(emittedModel.Value!.Graph.Nodes).OpType);
        }
        Assert.True(expected.SequenceEqual(ExecuteOnnx(emittedModel.Value, leftValues, rightValues)));
    }

    [Theory]
    [InlineData("greater", "Greater")]
    [InlineData("greater_equal", "GreaterOrEqual")]
    [InlineData("less", "Less")]
    [InlineData("less_equal", "LessOrEqual")]
    public void TorchComparisonAliasesMatchOnnxAndGeneratedRuntime(string torchName, string onnxName)
    {
        // TorchLib schema aliases: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py comparison overload groups.
        var comparison = onnxName switch
        {
            "Greater" => (Func<float, float, bool>)((left, right) => left > right),
            "GreaterOrEqual" => (left, right) => left >= right,
            "Less" => (left, right) => left < right,
            _ => (left, right) => left <= right,
        };
        var leftValues = new[] { 1f, 4f, 3f, 5f, 2f, 6f };
        var rightValues = new[] { 1f, 3f, 7f };
        var expected = Broadcast(leftValues, rightValues, comparison);
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            CreateTorchSource(torchName),
            CompilerTestSource.Float32("left"),
            CompilerTestSource.Float32("right")));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal(onnxName, Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.True(expected.SequenceEqual(ExecuteOnnx(emitted.Value!, leftValues, rightValues)));
        Assert.True(expected.SequenceEqual(ExecuteGeneratedModule(generated, leftValues, rightValues, emitted.Value)));
    }

    [Theory]
    [MemberData(nameof(ComparisonDtypeCases))]
    public void ComparisonOperatorsValidateTorchLibAndCpuDtypeIntersections(
        string opType,
        string elementTypeName,
        bool supported)
    {
        var elementType = Enum.Parse<CompilerElementType>(elementTypeName);
        var result = Compiler.CreateTreeFromOnnx(CreateTypedComparisonModel(opType, elementType, elementType));

        Assert.True(supported == result.IsSuccess, FormatDiagnostics(result.Diagnostics));
        if (!supported)
        {
            Assert.Contains(result.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
        }
    }

    [Theory]
    [InlineData("Greater")]
    [InlineData("GreaterOrEqual")]
    [InlineData("Less")]
    [InlineData("LessOrEqual")]
    public void OrderedComparisonsRejectFloat16CpuInputs(string opType)
    {
        var model = CreateTypedComparisonModel(opType, CompilerElementType.Float16, CompilerElementType.Float16);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("does not register this element type", StringComparison.Ordinal));
    }

    [Fact]
    public void EqualRejectsMismatchedKnownInputTypes()
    {
        var model = CreateTypedComparisonModel("Equal", CompilerElementType.Float32, CompilerElementType.Int32);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("requires matching input element types", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Equal")]
    [InlineData("NotEqual")]
    [InlineData("Greater")]
    [InlineData("GreaterOrEqual")]
    [InlineData("Less")]
    [InlineData("LessOrEqual")]
    public void IntegerComparisonMappingsPreserveInt32Values(string opType)
    {
        var leftValues = new[] { -4, 7, 3, 9 };
        var rightValues = new[] { -4, 6, 5, 10 };
        var model = CreateTypedComparisonModel(opType, CompilerElementType.Int32, CompilerElementType.Int32);

        var onnxTree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var generated = Compiler.GenerateSourceCode(onnxTree.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(onnxTree.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var expected = (opType switch
        {
            "Equal" => leftValues.Zip(rightValues, static (left, right) => left == right),
            "NotEqual" => leftValues.Zip(rightValues, static (left, right) => left != right),
            "Greater" => leftValues.Zip(rightValues, static (left, right) => left > right),
            "GreaterOrEqual" => leftValues.Zip(rightValues, static (left, right) => left >= right),
            "Less" => leftValues.Zip(rightValues, static (left, right) => left < right),
            "LessOrEqual" => leftValues.Zip(rightValues, static (left, right) => left <= right),
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        }).ToArray();
        Assert.Equal(expected, ExecuteGeneratedInt32Comparison(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt32Comparison(emitted.Value!, leftValues, rightValues));
    }

    [Theory]
    [InlineData("Equal")]
    [InlineData("Greater")]
    [InlineData("Less")]
    public void UInt8ComparisonMappingsMatchOnnxRuntimeAndTorchSharp(string opType)
    {
        var leftValues = new byte[] { 0, 3, 255, 7 };
        var rightValues = new byte[] { 0, 2, 1, 8 };
        var expected = opType switch
        {
            "Equal" => leftValues.Zip(rightValues, static (left, right) => left == right).ToArray(),
            "Greater" => leftValues.Zip(rightValues, static (left, right) => left > right).ToArray(),
            "Less" => leftValues.Zip(rightValues, static (left, right) => left < right).ToArray(),
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        };
        var imported = Compiler.CreateTreeFromOnnx(CreateTypedComparisonModel(
            opType,
            CompilerElementType.UInt8,
            CompilerElementType.UInt8));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        Assert.Equal(expected, ExecuteGeneratedUInt8Comparison(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnx(emitted.Value!,
            new DenseTensor<byte>(leftValues, [leftValues.Length]),
            new DenseTensor<byte>(rightValues, [rightValues.Length])));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [leftValues.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [rightValues.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var eagerOutput = opType switch
        {
            "Equal" => eagerLeft.eq(eagerRight),
            "Greater" => eagerLeft.gt(eagerRight),
            "Less" => eagerLeft.lt(eagerRight),
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        };
        Assert.Equal(expected, eagerOutput.data<bool>().ToArray());
    }

    [Theory]
    [MemberData(nameof(NumericComparisonRuntimeCases))]
    public void NumericComparisonMappingsMatchOnnxRuntimeAndTorchSharp(string opType, string elementTypeName)
    {
        switch (elementTypeName)
        {
            case "Float64":
                AssertNumericComparisonRuntimeParity(opType, CompilerElementType.Float64, global::TorchSharp.torch.ScalarType.Float64,
                    new double[] { -4.5, 7.25, 3.0, 9.5 }, new double[] { -4.5, 6.5, 5.0, 10.0 });
                break;
            case "Int8":
                AssertNumericComparisonRuntimeParity(opType, CompilerElementType.Int8, global::TorchSharp.torch.ScalarType.Int8,
                    new sbyte[] { -4, 7, 3, 9 }, new sbyte[] { -4, 6, 5, 10 });
                break;
            case "Int16":
                AssertNumericComparisonRuntimeParity(opType, CompilerElementType.Int16, global::TorchSharp.torch.ScalarType.Int16,
                    new short[] { -400, 700, 300, 900 }, new short[] { -400, 600, 500, 1000 });
                break;
            case "Int64":
                AssertNumericComparisonRuntimeParity(opType, CompilerElementType.Int64, global::TorchSharp.torch.ScalarType.Int64,
                    new long[] { -4, 7, 3, 9 }, new long[] { -4, 6, 5, 10 });
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(elementTypeName));
        }
    }

    [Fact]
    public void BooleanEqualMappingMatchesOnnxRuntimeAndTorchSharp()
    {
        var left = new[] { false, true, false, true };
        var right = new[] { false, false, true, true };
        var expected = left.Zip(right, static (l, r) => l == r).ToArray();
        var imported = Compiler.CreateTreeFromOnnx(CreateTypedComparisonModel("Equal", CompilerElementType.Boolean, CompilerElementType.Boolean));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        Assert.Equal(expected, ExecuteGeneratedTypedComparison(generated, left, right, global::TorchSharp.torch.ScalarType.Bool));
        Assert.Equal(expected, ExecuteOnnx(emitted.Value!, new DenseTensor<bool>(left, [left.Length]), new DenseTensor<bool>(right, [right.Length])));
        using var eagerLeft = global::TorchSharp.torch.tensor(left, [left.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var eagerRight = global::TorchSharp.torch.tensor(right, [right.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var eagerOutput = eagerLeft.eq(eagerRight);
        Assert.Equal(expected, eagerOutput.data<bool>().ToArray());
    }

    [Theory]
    [InlineData("input > 2f", "Greater")]
    [InlineData("2f < input", "Less")]
    [InlineData("input >= 2f", "GreaterOrEqual")]
    [InlineData("2f <= input", "LessOrEqual")]
    [InlineData("input == 2f", "Equal")]
    [InlineData("2f == input", "Equal")]
    [InlineData("input != 2f", "NotEqual")]
    [InlineData("2f != input", "NotEqual")]
    [InlineData("input.gt(2f)", "Greater")]
    [InlineData("torch.gt(input, 2f)", "Greater")]
    [InlineData("torch.lt(2f, input)", "Less")]
    public void ComparisonScalarLiteralsWorkInEitherOperandPosition(string expression, string expectedOperator)
    {
        // TorchLib converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_gt, aten_lt, aten_eq scalar overloads).
        var values = new[] { -1f, 2f, 3f, 5f };
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {expression}; }}";
        var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            source,
            CompilerTestSource.Float32("input")));

        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(expectedOperator, operation.Descriptor.Name);
        Assert.Single(imported.Value.Initializers);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = expression switch
        {
            "input > 2f" => eagerInput > 2f,
            "2f < input" => 2f < eagerInput,
            "input >= 2f" => eagerInput >= 2f,
            "2f <= input" => 2f <= eagerInput,
            "input == 2f" => eagerInput == 2f,
            "2f == input" => 2f == eagerInput,
            "input != 2f" => eagerInput != 2f,
            "2f != input" => 2f != eagerInput,
            "input.gt(2f)" => eagerInput > 2f,
            "torch.gt(input, 2f)" => eagerInput > 2f,
            "torch.lt(2f, input)" => 2f < eagerInput,
            _ => throw new ArgumentOutOfRangeException(nameof(expression)),
        };
        var expected = eagerOutput.data<bool>().ToArray();

        var path = Path.Combine(Path.GetTempPath(), $"onnxify-comparison-scalar-{Guid.NewGuid():N}.onnx");
        try
        {
            emitted.Value!.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(values, [values.Length])),
            ]);
            Assert.Equal(expected, results.Single().AsTensor<bool>().ToArray());
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }

        var generatedSource = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.ScalarComparison{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generatedSource)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "scalar_comparison", emitted.Value);
        using var generatedInput = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var generatedOutput = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [generatedInput])!;
        Assert.Equal(expected, generatedOutput.data<bool>().ToArray());
    }

    [Theory]
    [InlineData("input > threshold")]
    [InlineData("threshold < input")]
    [InlineData("input.gt(threshold)")]
    [InlineData("input != threshold")]
    [InlineData("threshold != input")]
    [InlineData("input.ne(threshold)")]
    [InlineData("torch.ne(threshold, input)")]
    public void ComparisonDynamicScalarOperandsAreRejectedWithSourceSpan(string expression)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float threshold) {{ return {expression}; }}";

        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Span is not null
            && (diagnostic.Message.Contains("scalar", StringComparison.OrdinalIgnoreCase)
                || diagnostic.Message.Contains("NotEqual", StringComparison.Ordinal)));
    }

    private static void AssertNumericComparisonRuntimeParity<T>(
        string opType,
        CompilerElementType elementType,
        global::TorchSharp.torch.ScalarType scalarType,
        T[] left,
        T[] right)
        where T : unmanaged, IComparable<T>, IEquatable<T>
    {
        var model = CreateTypedComparisonModel(opType, elementType, elementType);
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var expected = left.Zip(right, (l, r) => Compare(opType, l, r)).ToArray();

        Assert.Equal(expected, ExecuteGeneratedTypedComparison(generated, left, right, scalarType));
        Assert.Equal(expected, ExecuteOnnx(emitted.Value!, new DenseTensor<T>(left, [left.Length]), new DenseTensor<T>(right, [right.Length])));

        using var eagerLeft = CreateComparisonTensor(left, scalarType);
        using var eagerRight = CreateComparisonTensor(right, scalarType);
        using var eagerOutput = opType switch
        {
            "Equal" => eagerLeft.eq(eagerRight),
            "NotEqual" => eagerLeft.ne(eagerRight),
            "Greater" => eagerLeft.gt(eagerRight),
            "GreaterOrEqual" => eagerLeft.ge(eagerRight),
            "Less" => eagerLeft.lt(eagerRight),
            "LessOrEqual" => eagerLeft.le(eagerRight),
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        };
        Assert.Equal(expected, eagerOutput.data<bool>().ToArray());
    }

    private static bool Compare<T>(string opType, T left, T right)
        where T : IComparable<T>, IEquatable<T>
    {
        var comparison = left.CompareTo(right);
        return opType switch
        {
            "Equal" => comparison == 0,
            "NotEqual" => comparison != 0,
            "Greater" => comparison > 0,
            "GreaterOrEqual" => comparison >= 0,
            "Less" => comparison < 0,
            "LessOrEqual" => comparison <= 0,
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        };
    }

    private static void AssertUnaryPointwiseRuntime<T>(
        string opType,
        CompilerElementType elementType,
        global::TorchSharp.torch.ScalarType scalarType,
        T[] inputValues)
        where T : unmanaged
    {
        var model = CreateTypedUnaryModel(opType, elementType.ToString(), inputValues.Length);
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        using var eagerInput = CreatePointwiseTensor(inputValues, scalarType);
        using var eagerOutput = opType switch
        {
            "Abs" => eagerInput.abs(),
            "Neg" => -eagerInput,
            "Sign" => eagerInput.sign(),
            "Relu" => eagerInput.relu(),
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        };
        var expected = eagerOutput.data<T>().ToArray();

        Assert.Equal(expected, ExecuteGeneratedTypedUnary(generated, inputValues, scalarType));
        Assert.Equal(expected, ExecuteOnnxTypedUnary(emitted.Value!, inputValues));
    }

    private static global::TorchSharp.torch.Tensor CreatePointwiseTensor<T>(
        T[] values,
        global::TorchSharp.torch.ScalarType scalarType)
        where T : unmanaged
    {
        return values switch
        {
            byte[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            sbyte[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            short[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            int[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            long[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            float[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            double[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            Half[] data => global::TorchSharp.torch.tensor(data.Select(static value => (float)value).ToArray(), [data.Length], dtype: scalarType),
            _ => throw new ArgumentOutOfRangeException(nameof(values)),
        };
    }

    private static T[] ExecuteGeneratedTypedUnary<T>(
        CompilerResult<IFile[]> generated,
        T[] inputValues,
        global::TorchSharp.torch.ScalarType scalarType)
        where T : unmanaged
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.TypedUnary{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "typed_unary");
        using var input = CreatePointwiseTensor(inputValues, scalarType);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<T>().ToArray();
    }

    private static T[] ExecuteOnnxTypedUnary<T>(OnnxModel model, T[] inputValues)
        where T : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-unary-{typeof(T).Name}-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            if (inputValues is Half[] halfValues)
            {
                var halfInput = halfValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)(float)value).ToArray();
                var halfOutput = new global::Microsoft.ML.OnnxRuntime.Float16[halfValues.Length];
                using var inputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                    OrtMemoryInfo.DefaultInstance, halfInput, TensorElementType.Float16, [halfInput.Length], halfInput.Length * sizeof(ushort));
                using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                    OrtMemoryInfo.DefaultInstance, halfOutput, TensorElementType.Float16, [halfOutput.Length], halfOutput.Length * sizeof(ushort));
                session.Run(["input"], [inputBuffer], ["output"], [outputBuffer]);
                return halfOutput.Select(static value => (T)(object)(Half)(float)value).ToArray();
            }

            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<T>(inputValues, [inputValues.Length])),
            ]);
            return outputs.Single().AsTensor<T>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static global::TorchSharp.torch.Tensor CreateComparisonTensor<T>(T[] values, global::TorchSharp.torch.ScalarType scalarType)
        where T : unmanaged
    {
        return values switch
        {
            bool[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            double[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            sbyte[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            short[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            long[] data => global::TorchSharp.torch.tensor(data, [data.Length], dtype: scalarType),
            _ => throw new ArgumentOutOfRangeException(nameof(values)),
        };
    }

    [Theory]
    [InlineData("And")]
    [InlineData("Or")]
    [InlineData("Xor")]
    public void LogicalBinaryOperatorsRejectKnownNonBooleanInputs(string opType)
    {
        var model = CreateTypedComparisonModel(opType, CompilerElementType.Int32, CompilerElementType.Int32);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("accepts Boolean inputs only", StringComparison.Ordinal));
    }

    [Fact]
    public void LogicalNotRejectsKnownNonBooleanInput()
    {
        var model = CreateUnaryModel(
            OnnxTensorType.Create<int>([new OnnxDimension<long>(4)]),
            new Onnxify.Not("logical_not", new Onnxify.NotInputOutputOptions
            {
                X = new OnnxEdge("input"),
                Y = new OnnxEdge("output"),
            }),
            OnnxTensorType.Create<bool>([new OnnxDimension<long>(4)]));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("accepts Boolean inputs only", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Abs", "UInt16")]
    [InlineData("Abs", "Float16")]
    [InlineData("Neg", "Float16")]
    [InlineData("Neg", "UInt8")]
    [InlineData("Exp", "Int32")]
    [InlineData("Erf", "Float64")]
    [InlineData("Sqrt", "Float16")]
    [InlineData("Round", "Int32")]
    [InlineData("Sign", "Boolean")]
    [InlineData("Sign", "UInt16")]
    [InlineData("Sign", "UInt32")]
    [InlineData("Sign", "UInt64")]
    [InlineData("Relu", "UInt8")]
    [InlineData("Sigmoid", "Int32")]
    [InlineData("Tanh", "Int32")]
    [InlineData("IsNaN", "UInt8")]
    [InlineData("IsInf", "UInt8")]
    public void UnaryOperatorsRejectKnownTypesOutsideTorchAndCpuIntersection(string opType, string elementTypeName)
    {
        var model = CreateTypedUnaryModel(opType, elementTypeName);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("intersection does not include this type", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Abs", "Float32", true)]
    [InlineData("Abs", "Float64", true)]
    [InlineData("Abs", "Int8", true)]
    [InlineData("Abs", "Int16", true)]
    [InlineData("Abs", "Int32", true)]
    [InlineData("Abs", "Int64", true)]
    [InlineData("Abs", "UInt8", true)]
    [InlineData("Abs", "Float16", false)]
    [InlineData("Abs", "BFloat16", false)]
    [InlineData("Abs", "UInt16", false)]
    [InlineData("Neg", "Float32", true)]
    [InlineData("Neg", "Float64", true)]
    [InlineData("Neg", "Int8", true)]
    [InlineData("Neg", "Int16", true)]
    [InlineData("Neg", "Int32", true)]
    [InlineData("Neg", "Int64", true)]
    [InlineData("Neg", "Float16", false)]
    [InlineData("Neg", "BFloat16", false)]
    [InlineData("Neg", "UInt8", false)]
    [InlineData("Neg", "UInt16", false)]
    public void AbsAndNegValidateAuditedCpuAndTorchDtypeIntersections(
        string opType,
        string elementTypeName,
        bool supported)
    {
        var result = Compiler.CreateTreeFromOnnx(CreateTypedUnaryModel(opType, elementTypeName));

        Assert.Equal(supported, result.IsSuccess);
        if (!supported)
        {
            Assert.Contains(result.Diagnostics, diagnostic =>
                diagnostic.Code == CompilerDiagnosticCodes.Unsupported
                && diagnostic.Message.Contains("intersection does not include this type", StringComparison.Ordinal));
        }
    }

    [Theory]
    [MemberData(nameof(AbsNegRuntimeCases))]
    public void AbsAndNegMappingsMatchGeneratedTorchSharpAndOnnxRuntime(string opType, string elementTypeName)
    {
        var elementType = Enum.Parse<CompilerElementType>(elementTypeName);
        switch (elementTypeName)
        {
            case "Float32":
                AssertUnaryPointwiseRuntime(opType, elementType, global::TorchSharp.torch.ScalarType.Float32, new[] { -4f, 0f, 7f, 2f });
                break;
            case "Float64":
                AssertUnaryPointwiseRuntime(opType, elementType, global::TorchSharp.torch.ScalarType.Float64, new[] { -4d, 0d, 7d, 2d });
                break;
            case "Int8":
                AssertUnaryPointwiseRuntime(opType, elementType, global::TorchSharp.torch.ScalarType.Int8, new sbyte[] { -4, 0, 7, 2 });
                break;
            case "Int16":
                AssertUnaryPointwiseRuntime(opType, elementType, global::TorchSharp.torch.ScalarType.Int16, new short[] { -400, 0, 700, 200 });
                break;
            case "Int32":
                AssertUnaryPointwiseRuntime(opType, elementType, global::TorchSharp.torch.ScalarType.Int32, new[] { -40000, 0, 70000, 20000 });
                break;
            case "Int64":
                AssertUnaryPointwiseRuntime(opType, elementType, global::TorchSharp.torch.ScalarType.Int64, new long[] { -40000, 0, 70000, 20000 });
                break;
            case "UInt8":
                AssertUnaryPointwiseRuntime(opType, elementType, global::TorchSharp.torch.ScalarType.Byte, new byte[] { 0, 3, 255, 12 });
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(elementTypeName));
        }
    }

    [Theory]
    [MemberData(nameof(SignIntegerRuntimeCases))]
    public void SignIntegerMappingsMatchGeneratedTorchSharpAndOnnxRuntime(string elementTypeName)
    {
        switch (elementTypeName)
        {
            case "Int8":
                AssertUnaryPointwiseRuntime("Sign", CompilerElementType.Int8, global::TorchSharp.torch.ScalarType.Int8, new sbyte[] { -4, 0, 7, -2 });
                break;
            case "Int16":
                AssertUnaryPointwiseRuntime("Sign", CompilerElementType.Int16, global::TorchSharp.torch.ScalarType.Int16, new short[] { -400, 0, 700, -200 });
                break;
            case "Int32":
                AssertUnaryPointwiseRuntime("Sign", CompilerElementType.Int32, global::TorchSharp.torch.ScalarType.Int32, new[] { -40000, 0, 70000, -20000 });
                break;
            case "Int64":
                AssertUnaryPointwiseRuntime("Sign", CompilerElementType.Int64, global::TorchSharp.torch.ScalarType.Int64, new long[] { -40000, 0, 70000, -20000 });
                break;
            case "UInt8":
                AssertUnaryPointwiseRuntime("Sign", CompilerElementType.UInt8, global::TorchSharp.torch.ScalarType.Byte, new byte[] { 0, 3, 255, 12 });
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(elementTypeName));
        }
    }

    [Fact]
    public void SignFloat16MappingMatchesGeneratedTorchSharpAndOnnxRuntime()
    {
        AssertUnaryPointwiseRuntime("Sign", CompilerElementType.Float16, global::TorchSharp.torch.ScalarType.Float16,
            new Half[] { (Half)float.NegativeInfinity, (Half)(-4f), (Half)(-0f), (Half)0f, (Half)7f, (Half)float.PositiveInfinity, (Half)float.NaN });
    }

    [Theory]
    [InlineData("Abs", "Int32", "Float32")]
    [InlineData("Sign", "Float64", "Float32")]
    [InlineData("IsNaN", "Float32", "Int32")]
    public void UnaryMethodOperatorsRejectMismatchedOutputTypes(string opType, string inputTypeName, string outputTypeName)
    {
        var model = CreateTypedUnaryModel(opType, inputTypeName, length: 2, outputElementTypeName: outputTypeName);

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type", StringComparison.Ordinal));
    }

    [Fact]
    public void ReluInt8ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        AssertUnaryPointwiseRuntime("Relu", CompilerElementType.Int8, global::TorchSharp.torch.ScalarType.Int8, new sbyte[] { -4, 0, 7, -2 });
    }

    [Fact]
    public void ReluFloat16ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var inputValues = new Half[] { (Half)(-2.5f), (Half)0f, (Half)3.25f, (Half)(-4f) };
        var model = CreateTypedUnaryModel("Relu", "Float16");
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues.Select(static value => (float)value).ToArray(), [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = eagerInput.relu();
        var expected = eagerOutput.data<Half>().ToArray();

        Assert.Equal(expected, ExecuteGeneratedTypedUnary(generated, inputValues, global::TorchSharp.torch.ScalarType.Float16));
        Assert.Equal(expected, ExecuteOnnxTypedUnary(emitted.Value!, inputValues));
    }

    [Fact]
    public void SignBFloat16MappingMatchesGeneratedTorchSharpAndOnnxRuntime()
    {
        var inputValues = new[] { float.NegativeInfinity, -4f, -0f, 0f, 7f, float.PositiveInfinity, float.NaN };
        var model = CreateBFloat16SignModel(inputValues.Length);

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(["Sign", "Cast"], imported.Value!.Operations
            .OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Descriptor.Name));
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.BFloat16);
        using var eagerOutput = eagerInput.sign().to_type(global::TorchSharp.torch.ScalarType.Float32);
        var expected = eagerOutput.data<float>().ToArray();
        AssertSpecialSignFloatResultsEqual(expected, ExecuteGeneratedFloat32Unary(generated, inputValues, global::TorchSharp.torch.ScalarType.BFloat16));
        AssertSpecialSignFloatResultsEqual(expected, ExecuteOnnxBFloat16Sign(emitted.Value!, inputValues));
    }

    private static OnnxModel CreateBFloat16SignModel(int length)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new OnnxDimension[] { new OnnxDimension<long>(length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Onnxify.Data.Numerics.BFloat16>(dimensions));
        var sign = model.Graph.AddValue("sign", OnnxTensorType.Create<Onnxify.Data.Numerics.BFloat16>(dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(dimensions));
        model.Graph.AddNode(new Onnxify.Sign("sign", new Onnxify.SignInputOutputOptions
        {
            Input = new OnnxEdge(input.Name),
            Output = new OnnxEdge(sign.Name),
        }));
        model.Graph.AddNode(new Onnxify.Cast("cast", new Onnxify.CastInputOutputOptions
        {
            Input = new OnnxEdge(sign.Name),
            Output = new OnnxEdge(output.Name),
            RoundMode = null,
            Saturate = null,
            To = 1,
        }));
        return model;
    }

    private static float[] ExecuteOnnxBFloat16Sign(OnnxModel model, float[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-sign-bfloat16-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var rawInput = inputValues
                .Select(static value => new Onnxify.Data.Numerics.BFloat16(value).Value)
                .ToArray();
            var pin = System.Runtime.InteropServices.GCHandle.Alloc(rawInput, System.Runtime.InteropServices.GCHandleType.Pinned);
            try
            {
                using var input = OrtValue.CreateTensorValueWithData(
                    OrtMemoryInfo.DefaultInstance,
                    TensorElementType.BFloat16,
                    [rawInput.Length],
                    pin.AddrOfPinnedObject(),
                    rawInput.Length * sizeof(ushort));
                using var outputs = session.Run(new RunOptions(), ["input"], [input], ["output"]);
                return outputs.Single().GetTensorDataAsSpan<float>().ToArray();
            }
            finally
            {
                pin.Free();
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

    [Theory]
    [MemberData(nameof(FloatUnaryDtypeCases))]
    public void StandardFloatUnaryOperatorsValidateCpuAndTorchDtypeIntersection(
        string opType,
        string elementTypeName,
        bool supported)
    {
        var result = Compiler.CreateTreeFromOnnx(CreateTypedUnaryModel(opType, elementTypeName));

        Assert.Equal(supported, result.IsSuccess);
        if (!supported)
        {
            Assert.Contains(result.Diagnostics, diagnostic =>
                diagnostic.Code == CompilerDiagnosticCodes.Unsupported
                && diagnostic.Message.Contains("intersection does not include this type", StringComparison.Ordinal));
        }
    }

    [Theory]
    [MemberData(nameof(FloatUnaryFloat32RuntimeCases))]
    public void StandardFloatUnaryFloat32MappingsMatchGeneratedTorchSharpAndOnnxRuntime(string opType)
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py (the corresponding aten_<opType> TFloat function).
        // CPU kernel registrations: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc.
        var inputValues = opType switch
        {
            "Acosh" => new[] { 1f, 1.5f, 4f, 10f },
            "Acos" or "Asin" => new[] { -1f, -0.5f, 0.5f, 1f },
            "Atanh" => new[] { -0.9f, -0.5f, 0.5f, 0.9f },
            "Log" => new[] { 0.1f, 0.5f, 2f, 10f },
            "Sqrt" => new[] { 0f, 0.5f, 1f, 4f },
            "Tan" => new[] { -1.2f, -0.5f, 0.5f, 1.2f },
            _ => new[] { -4f, -1f, 1f, 4f },
        };
        var imported = Compiler.CreateTreeFromOnnx(CreateTypedUnaryModel(opType, "Float32"));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var torchSource = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return input.{opType.ToLowerInvariant()}(); }}";
        var scanned = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            torchSource,
            CompilerTestSource.Float32("input")));
        Assert.True(scanned.IsSuccess, FormatDiagnostics(scanned.Diagnostics));
        var scannedStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(scanned.Value!.Operations));
        var importedStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(importedStep.Descriptor, scannedStep.Descriptor);
        var scannedOnnx = Compiler.GenerateOnnx(scanned.Value!);
        Assert.True(scannedOnnx.IsSuccess, FormatDiagnostics(scannedOnnx.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = ApplyStandardFloatUnary(opType, eagerInput);
        var expected = eagerOutput.data<float>().ToArray();
        AssertCloseFloat(expected, ExecuteGeneratedTypedUnary(generated, inputValues, global::TorchSharp.torch.ScalarType.Float32));
        AssertCloseFloat(expected, ExecuteOnnxTypedUnary(emitted.Value!, inputValues));
        AssertCloseFloat(expected, ExecuteOnnxTypedUnary(scannedOnnx.Value!, inputValues));
    }

    [Theory]
    [MemberData(nameof(FloatUnaryFloat64RuntimeCases))]
    public void StandardFloatUnaryFloat64MappingsMatchGeneratedTorchSharpAndOnnxRuntime(string opType)
    {
        var inputValues = opType switch
        {
            "Acosh" => new[] { 1d, 1.5d, 4d, 10d },
            "Acos" or "Asin" => new[] { -1d, -0.5d, 0.5d, 1d },
            "Atanh" => new[] { -0.9d, -0.5d, 0.5d, 0.9d },
            "Log" => new[] { 0.1d, 0.5d, 2d, 10d },
            "Sqrt" => new[] { 0d, 0.5d, 1d, 4d },
            "Tan" => new[] { -1.2d, -0.5d, 0.5d, 1.2d },
            _ => new[] { -4d, -1d, 1d, 4d },
        };
        var imported = Compiler.CreateTreeFromOnnx(CreateTypedUnaryModel(opType, "Float64"));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = ApplyStandardFloatUnary(opType, eagerInput);
        var expected = eagerOutput.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteGeneratedTypedUnary(generated, inputValues, global::TorchSharp.torch.ScalarType.Float64));
        AssertCloseDouble(expected, ExecuteOnnxTypedUnary(emitted.Value!, inputValues));
    }

    private static global::TorchSharp.torch.Tensor ApplyStandardFloatUnary(string opType, global::TorchSharp.torch.Tensor input) => opType switch
    {
        "Acosh" => input.acosh(),
        "Acos" => input.acos(),
        "Asinh" => input.asinh(),
        "Asin" => input.asin(),
        "Atanh" => input.atanh(),
        "Atan" => input.atan(),
        "Ceil" => input.ceil(),
        "Cosh" => input.cosh(),
        "Cos" => input.cos(),
        "Exp" => input.exp(),
        "Floor" => input.floor(),
        "Log" => input.log(),
        "Reciprocal" => input.reciprocal(),
        "Sinh" => input.sinh(),
        "Sin" => input.sin(),
        "Sqrt" => input.sqrt(),
        "Tan" => input.tan(),
        _ => throw new ArgumentOutOfRangeException(nameof(opType)),
    };

    [Theory]
    [InlineData("IsNaN")]
    [InlineData("IsInf")]
    public void FloatingClassificationOperatorsAcceptBFloat16(string opType)
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py (aten_isnan/aten_isinf, TFloat).
        // Runtime kernels: third_party/onnxruntime/onnxruntime/core/providers/cpu/tensor/isnan.cc and isinf.cc (BFloat16 registrations).
        var model = CreateTypedUnaryModel(opType, "BFloat16");

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.True(result.IsSuccess, FormatDiagnostics(result.Diagnostics));
    }

    [Fact]
    public void IsFiniteCompositeAcceptsBFloat16()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_isfinite.
        // Runtime kernels: third_party/onnxruntime/onnxruntime/core/providers/cpu/tensor/isnan.cc and isinf.cc (BFloat16 registrations).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Onnxify.Data.Numerics.BFloat16>(dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>(dimensions));
        var inf = model.Graph.AddValue("inf", OnnxTensorType.Create<bool>(dimensions));
        var notInf = model.Graph.AddValue("not_inf", OnnxTensorType.Create<bool>(dimensions));
        var nan = model.Graph.AddValue("nan", OnnxTensorType.Create<bool>(dimensions));
        var notNan = model.Graph.AddValue("not_nan", OnnxTensorType.Create<bool>(dimensions));
        model.Graph.AddNode(new Onnxify.IsInf("isinf", new Onnxify.IsInfInputOutputOptions { X = new OnnxEdge(input.Name), Y = inf }));
        model.Graph.AddNode(new Onnxify.Not("notinf", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(inf.Name), Y = notInf }));
        model.Graph.AddNode(new Onnxify.IsNaN("isnan", new Onnxify.IsNaNInputOutputOptions { X = new OnnxEdge(input.Name), Y = nan }));
        model.Graph.AddNode(new Onnxify.Not("notnan", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(nan.Name), Y = notNan }));
        model.Graph.AddNode(new Onnxify.And("and", new Onnxify.AndInputOutputOptions { A = new OnnxEdge(notInf.Name), B = new OnnxEdge(notNan.Name), C = new OnnxEdge(output.Name) }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.True(result.IsSuccess, FormatDiagnostics(result.Diagnostics));
        Assert.Equal("IsFinite", Assert.IsType<CompilerOnnxStep>(Assert.Single(result.Value!.Operations)).Descriptor.Name);
    }

    [Theory]
    [InlineData("IsNaN")]
    [InlineData("IsInf")]
    [InlineData("IsFinite")]
    public void FloatingClassificationBFloat16MatchesOnnxRuntimeAndTorchSharp(string opType)
    {
        var inputValues = new[]
        {
            new Onnxify.Data.Numerics.BFloat16(float.NegativeInfinity),
            new Onnxify.Data.Numerics.BFloat16(-1f),
            new Onnxify.Data.Numerics.BFloat16(float.PositiveInfinity),
            new Onnxify.Data.Numerics.BFloat16(float.NaN),
        };
        var expected = opType switch
        {
            "IsNaN" => new[] { false, false, false, true },
            "IsInf" => new[] { true, false, true, false },
            _ => new[] { false, true, false, false },
        };
        var sourceCall = opType switch
        {
            "IsNaN" => "torch.isnan(input)",
            "IsInf" => "torch.isinf(input)",
            _ => "torch.isfinite(input)",
        };
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {sourceCall}; }}";
        var scanned = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));
        Assert.True(scanned.IsSuccess, FormatDiagnostics(scanned.Diagnostics));
        Assert.Equal(opType, Assert.IsType<CompilerOnnxStep>(Assert.Single(scanned.Value!.Operations)).Descriptor.Name);

        var model = opType == "IsFinite" ? CreateBFloat16IsFiniteModel() : CreateTypedUnaryModel(opType, "BFloat16");
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(opType, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(
            inputValues.Select(static value => value.ToSingle()).ToArray(),
            [inputValues.Length],
            dtype: global::TorchSharp.torch.ScalarType.BFloat16);
        using var eagerOutput = opType switch
        {
            "IsNaN" => global::TorchSharp.torch.isnan(eagerInput),
            "IsInf" => global::TorchSharp.torch.isinf(eagerInput),
            _ => global::TorchSharp.torch.isfinite(eagerInput),
        };
        Assert.Equal(expected, eagerOutput.data<bool>().ToArray());
        Assert.Equal(expected, ExecuteGeneratedUnaryModule(generated, inputValues));
        Assert.Equal(expected, ExecuteOnnxUnary(emitted.Value!, inputValues));
    }

    private static OnnxModel CreateBFloat16IsFiniteModel()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Onnxify.Data.Numerics.BFloat16>(dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>(dimensions));
        var inf = model.Graph.AddValue("inf", OnnxTensorType.Create<bool>(dimensions));
        var notInf = model.Graph.AddValue("not_inf", OnnxTensorType.Create<bool>(dimensions));
        var nan = model.Graph.AddValue("nan", OnnxTensorType.Create<bool>(dimensions));
        var notNan = model.Graph.AddValue("not_nan", OnnxTensorType.Create<bool>(dimensions));
        model.Graph.AddNode(new Onnxify.IsInf("isinf", new Onnxify.IsInfInputOutputOptions { X = new OnnxEdge(input.Name), Y = inf }));
        model.Graph.AddNode(new Onnxify.Not("notinf", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(inf.Name), Y = notInf }));
        model.Graph.AddNode(new Onnxify.IsNaN("isnan", new Onnxify.IsNaNInputOutputOptions { X = new OnnxEdge(input.Name), Y = nan }));
        model.Graph.AddNode(new Onnxify.Not("notnan", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(nan.Name), Y = notNan }));
        model.Graph.AddNode(new Onnxify.And("and", new Onnxify.AndInputOutputOptions { A = new OnnxEdge(notInf.Name), B = new OnnxEdge(notNan.Name), C = new OnnxEdge(output.Name) }));
        return model;
    }

    [Theory]
    [InlineData("Erf")]
    [InlineData("Round")]
    public void UnaryFloat16KernelsWithExplicitCpuRegistrationsRemainImportable(string opType)
    {
        var model = CreateTypedUnaryModel(opType, "Float16");

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.True(result.IsSuccess, FormatDiagnostics(result.Diagnostics));
    }

    [Fact]
    public void ReluInt32ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var inputValues = new[] { -2, 0, 3, -4 };
        var expected = new[] { 0, 0, 3, 0 };
        var imported = Compiler.CreateTreeFromOnnx(CreateTypedUnaryModel("Relu", "Int32"));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt32Unary(generated, "unary", inputValues));
        Assert.Equal(expected, ExecuteOnnxInt32Unary(emitted.Value!, inputValues));
    }

    [Fact]
    public void ReluFloat64ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var inputValues = new[] { -2.5d, 0d, 3.25d, -4d };
        var expected = new[] { 0d, 0d, 3.25d, 0d };
        var imported = Compiler.CreateTreeFromOnnx(CreateTypedUnaryModel("Relu", "Float64"));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedFloat64Unary(generated, inputValues));
        Assert.Equal(expected, ExecuteOnnxFloat64Unary(emitted.Value!, inputValues));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = eagerInput.relu();
        Assert.Equal(expected, eagerOutput.data<double>().ToArray());
    }

    [Theory]
    [InlineData("Condition", "Int32", "Float32")]
    [InlineData("Value", "Boolean", "Float16")]
    [InlineData("BranchMismatch", "Boolean", "Int32")]
    public void WhereRejectsKnownInputsOutsideItsCpuAndTorchIntersection(
        string invalidCase,
        string conditionType,
        string valueType)
    {
        var model = CreateTypedWhereModel(invalidCase, conditionType, valueType);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
    }

    [Fact]
    public void ClipRejectsFloatBoundsForKnownNonFloatInput()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<int>([4]));
        var minimum = model.Graph.AddInput("minimum", OnnxTensorType.Create<float>([1]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([4]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = minimum,
            Output = output,
        }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("must match input element type", StringComparison.Ordinal));
    }

    [Fact]
    public void ClipRejectsOutputElementTypeThatDiffersFromInput()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>([4]));
        var minimum = model.Graph.AddInput("minimum", OnnxTensorType.Create<float>([1]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([4]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = minimum,
            Output = output,
        }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Float16", true)]
    [InlineData("Float32", true)]
    [InlineData("Float64", true)]
    [InlineData("Int8", true)]
    [InlineData("Int32", true)]
    [InlineData("Int64", true)]
    [InlineData("Boolean", false)]
    [InlineData("Int16", false)]
    [InlineData("UInt8", false)]
    public void ClipValidatesInputAndBoundDtypesAgainstAuditedIntersection(string typeName, bool supported)
    {
        static OnnxTensorType TensorType(string name, OnnxDimension[] dimensions) => name switch
        {
            "Boolean" => OnnxTensorType.Create<bool>(dimensions),
            "Float16" => OnnxTensorType.Create<Half>(dimensions),
            "Float32" => OnnxTensorType.Create<float>(dimensions),
            "Float64" => OnnxTensorType.Create<double>(dimensions),
            "Int8" => OnnxTensorType.Create<sbyte>(dimensions),
            "Int16" => OnnxTensorType.Create<short>(dimensions),
            "Int32" => OnnxTensorType.Create<int>(dimensions),
            "Int64" => OnnxTensorType.Create<long>(dimensions),
            "UInt8" => OnnxTensorType.Create<byte>(dimensions),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unsupported Clip test fixture type."),
        };

        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", TensorType(typeName, [new OnnxDimension<long>(4)]));
        var min = model.Graph.AddInput("minimum", TensorType(typeName, [new OnnxDimension<long>(1)]));
        var output = model.Graph.AddOutput("output", TensorType(typeName, [new OnnxDimension<long>(4)]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = min,
            Output = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.Equal(supported, imported.IsSuccess);
        if (!supported)
        {
            Assert.Contains(imported.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
        }
    }

    [Fact]
    public void ClipFloat64BoundsPreservePrecisionThroughTorchSharpAndOnnxRuntime()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_clamp (CastLike scalar bounds to TReal input).
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/clip_test.cc (Clip double cases).
        const double minimum = -1.23456789012345d;
        const double maximum = 2.34567890123456d;
        var values = new[] { -4d, 0d, 4d };
        var expected = new[] { minimum, 0d, maximum };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>([3]));
        var min = model.Graph.AddTensor("minimum", [], [minimum]);
        var max = model.Graph.AddTensor("maximum", [], [maximum]);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([3]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = min,
            Max = max,
            Output = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("clamp(-1.23456789012345d, 2.34567890123456d)", generated.SourceCode());
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedDoubleClip(generated, values, model));
        Assert.Equal(expected, ExecuteOnnxDoubleClip(emitted.Value!, values));

        using var eagerInput = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = eagerInput.clamp(minimum, maximum);
        Assert.Equal(expected, eagerOutput.data<double>().ToArray());
    }

    [Fact]
    public void ClipInt32ScalarBoundsAreImportable()
    {
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/clip_test.cc (Clip_int32).
        var inputValues = new[] { -4, 0, 4 };
        var expected = new[] { -2, 0, 4 };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<int>([inputValues.Length]));
        var min = model.Graph.AddTensor("minimum", [], [-2]);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([inputValues.Length]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = min,
            Output = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("clamp(-2, null)", generated.SourceCode());
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt32Clip(generated, inputValues, model));
        Assert.Equal(expected, ExecuteOnnxInt32Clip(emitted.Value!, inputValues));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerOutput = eagerInput.clamp_min(-2);
        Assert.Equal(expected, eagerOutput.data<int>().ToArray());
    }

    [Fact]
    public void ClipInt64ScalarBoundMatchesRuntimeAndGeneratedTorchSharp()
    {
        var inputValues = new long[] { -4, 0, 4 };
        var expected = new long[] { -2, 0, 4 };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<long>([inputValues.Length]));
        var minimum = model.Graph.AddTensor("minimum", [], [-2L]);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<long>([inputValues.Length]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = minimum,
            Output = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt64Clip(generated, inputValues, model));
        Assert.Equal(expected, ExecuteOnnxInt64Clip(emitted.Value!, inputValues));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerOutput = eagerInput.clamp_min(-2L);
        Assert.Equal(expected, eagerOutput.data<long>().ToArray());
    }

    [Fact]
    public void ClipInt8ScalarBoundMatchesRuntimeAndGeneratedTorchSharp()
    {
        var inputValues = new sbyte[] { -4, 0, 4 };
        var expected = new sbyte[] { -2, 0, 4 };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<sbyte>([inputValues.Length]));
        var minimum = model.Graph.AddTensor("minimum", [], [(sbyte)-2]);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<sbyte>([inputValues.Length]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = minimum,
            Output = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt8Clip(generated, inputValues, model));
        Assert.Equal(expected, ExecuteOnnxInt8Clip(emitted.Value!, inputValues));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int8);
        using var eagerOutput = eagerInput.clamp_min(-2);
        Assert.Equal(expected, eagerOutput.data<sbyte>().ToArray());
    }

    [Fact]
    public void WhereInt32ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var model = CreateTypedWhereModel("Valid", "Boolean", "Int32");
        var conditionValues = new[] { true, false, true, false };
        var xValues = new[] { 10, 20, 30, 40 };
        var yValues = new[] { -1, -2, -3, -4 };
        var expected = new[] { 10, -2, 30, -4 };

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt32Where(generated, conditionValues, xValues, yValues));
        Assert.Equal(expected, ExecuteOnnxInt32Where(emitted.Value!, conditionValues, xValues, yValues));
    }

    [Fact]
    public void WhereInt64ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var model = CreateTypedWhereModel("Valid", "Boolean", "Int64");
        var conditionValues = new[] { true, false, true, false };
        var xValues = new long[] { 10, 20, 30, 40 };
        var yValues = new long[] { -1, -2, -3, -4 };
        var expected = new long[] { 10, -2, 30, -4 };

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt64Where(generated, conditionValues, xValues, yValues));
        Assert.Equal(expected, ExecuteOnnxInt64Where(emitted.Value!, conditionValues, xValues, yValues));

        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var x = global::TorchSharp.torch.tensor(xValues, [xValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var y = global::TorchSharp.torch.tensor(yValues, [yValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var actual = global::TorchSharp.torch.where(condition, x, y);
        Assert.Equal(expected, actual.data<long>().ToArray());
    }

    [Fact]
    public void WhereUInt8ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var model = CreateTypedWhereModel("Valid", "Boolean", "UInt8");
        var conditionValues = new[] { true, false, true, false };
        var xValues = new byte[] { 10, 20, 30, 40 };
        var yValues = new byte[] { 1, 2, 3, 4 };
        var expected = new byte[] { 10, 2, 30, 4 };

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedUInt8Where(generated, conditionValues, xValues, yValues));
        Assert.Equal(expected, ExecuteOnnxUInt8Where(emitted.Value!, conditionValues, xValues, yValues));

        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var x = global::TorchSharp.torch.tensor(xValues, [xValues.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var y = global::TorchSharp.torch.tensor(yValues, [yValues.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var actual = global::TorchSharp.torch.where(condition, x, y);
        Assert.Equal(expected, actual.data<byte>().ToArray());
    }

    [Fact]
    public void WhereFloat64ImportExportAndGeneratedTorchSharpPreserveValues()
    {
        var model = CreateTypedWhereModel("Valid", "Boolean", "Float64");
        var conditionValues = new[] { true, false, true, false };
        var xValues = new[] { 1.25d, -2.5d, 3.75d, -4.5d };
        var yValues = new[] { -1.5d, 2.25d, -3.0d, 4.5d };
        var expected = new[] { 1.25d, 2.25d, 3.75d, 4.5d };

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedFloat64Where(generated, conditionValues, xValues, yValues));
        Assert.Equal(expected, ExecuteOnnxFloat64Where(emitted.Value!, conditionValues, xValues, yValues));

        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var x = global::TorchSharp.torch.tensor(xValues, [xValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var y = global::TorchSharp.torch.tensor(yValues, [yValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var actual = global::TorchSharp.torch.where(condition, x, y);
        Assert.Equal(expected, actual.data<double>().ToArray());
    }

    [Fact]
    public void WhereScalarOverloadsUseTheTensorValueDtypeAndMatchOnnxRuntime()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_where (Scalar, ScalarSelf, ScalarOther overloads).
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/where_op_test.cc (WhereOpTest.Broadcast).
        var conditionValues = new[] { true, false, true, false };
        var tensorValues = new[] { 10f, 20f, 30f, 40f };
        var cases = new[]
        {
            (Call: "torch.where(condition, values, 2f)", Expected: new[] { 10f, 2f, 30f, 2f }, ScalarFirst: false),
            (Call: "torch.where(condition, 2f, values)", Expected: new[] { 2f, 20f, 2f, 40f }, ScalarFirst: true),
        };

        foreach (var testCase in cases)
        {
            var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor condition, global::TorchSharp.torch.Tensor values) {{ return {testCase.Call}; }}";
            var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
                source,
                CompilerTestSource.Boolean("condition"),
                CompilerTestSource.Float32("values")));
            Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
            var generated = Compiler.GenerateOnnx(imported.Value!);
            Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
            Assert.Equal("Where", Assert.Single(generated.Value!.Graph.Nodes).OpType);
            var scalarInitializer = Assert.Single(generated.Value.Graph.Initializers);
            Assert.Equal(typeof(float), scalarInitializer.DataType);

            using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
            using var values = global::TorchSharp.torch.tensor(tensorValues, [tensorValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
            using var scalar = global::TorchSharp.torch.tensor(2f, dtype: global::TorchSharp.torch.ScalarType.Float32);
            using var eager = testCase.ScalarFirst
                ? global::TorchSharp.torch.where(condition, scalar, values)
                : global::TorchSharp.torch.where(condition, values, scalar);
            Assert.Equal(testCase.Expected, eager.data<float>().ToArray());
            Assert.Equal(testCase.Expected, ExecuteWhereScalarOnnx(generated.Value, conditionValues, tensorValues));
        }
    }

    [Fact]
    public void MaskedFillLowersToWhereAndMatchesOnnxRuntimeAndTorchSharp()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_masked_fill.
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/where_op_test.cc.
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor values, global::TorchSharp.torch.Tensor condition) { return values.masked_fill(condition, 2f); }";
        var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            source,
            CompilerTestSource.Float32("values"),
            CompilerTestSource.Boolean("condition")));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("torch.where(condition,", generated.SourceCode(), StringComparison.Ordinal);
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal("Where", Assert.Single(emitted.Value!.Graph.Nodes).OpType);

        var conditionValues = new[] { true, false, true, false };
        var values = new[] { 10f, 20f, 30f, 40f };
        var expected = new[] { 2f, 20f, 2f, 40f };
        Assert.Equal(expected, ExecuteWhereScalarOnnx(emitted.Value, conditionValues, values));
        Assert.Equal(expected, ExecuteGeneratedMaskedFill(generated, conditionValues, values));

        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var eagerValues = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eager = eagerValues.masked_fill(condition, 2f);
        Assert.Equal(expected, eager.data<float>().ToArray());

    }

    [Theory]
    [InlineData("torch.where(condition, scalar, values)")]
    [InlineData("torch.where(condition, values, scalar)")]
    public void WhereDynamicScalarValuesAreRejectedWithSourceSpan(string expression)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor condition, global::TorchSharp.torch.Tensor values, float scalar) {{ return {expression}; }}";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Span is not null
            && diagnostic.Message.Contains("compile-time scalar literals", StringComparison.Ordinal));
    }

    [Theory]
    [MemberData(nameof(LogicalCases))]
    public void LogicalMappingsAreBidirectionalAndMatchOnnxRuntime(
        string onnxName,
        string torchName,
        Func<bool, bool, bool> operation
    )
    {
        // Torch converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (logical_and, logical_or, logical_xor), exercised by ops_test.py::test_output_match_opinfo_.
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (And, Or, Xor, Xor_bcast3v2d).
        var leftValues = new[] { true, false, true, false, true, false };
        var rightValues = new[] { false, true, true };
        var expected = Broadcast(leftValues, rightValues, operation);
        var model = CreateModel(onnxName, isLogical: true);

        var onnxTree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var onnxStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(onnxTree.Value!.Operations));
        Assert.Equal(onnxName, onnxStep.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, onnxStep.Descriptor.Capability);

        var generatedSource = Compiler.GenerateSourceCode(onnxTree.Value);
        Assert.True(generatedSource.IsSuccess, FormatDiagnostics(generatedSource.Diagnostics));
        Assert.True(expected.SequenceEqual(ExecuteGeneratedModule(generatedSource, leftValues, rightValues)));

        var torchSource = CreateTorchSource(torchName);
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            torchSource,
            CompilerTestSource.Boolean("left"),
            CompilerTestSource.Boolean("right")));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations));
        Assert.Equal(onnxStep.Descriptor, torchStep.Descriptor);

        var emittedModel = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emittedModel.IsSuccess, FormatDiagnostics(emittedModel.Diagnostics));
        Assert.Equal(onnxName, Assert.Single(emittedModel.Value!.Graph.Nodes).OpType);
        Assert.True(expected.SequenceEqual(ExecuteOnnx(emittedModel.Value, leftValues, rightValues)));
    }

    [Fact]
    public void LogicalNotMappingIsBidirectionalAndMatchesOnnxRuntime()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (logical_not), exercised by ops_test.py::test_output_match_opinfo_.
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Not).
        var inputValues = new[] { true, false, true, false };
        var expected = new[] { false, true, false, true };
        var model = CreateUnaryModel(
            inputType: OnnxTensorType.Create<bool>([new OnnxDimension<long>(4)]),
            node: new Onnxify.Not(
                "logical_not",
                new Onnxify.NotInputOutputOptions
                {
                    X = new OnnxEdge("input"),
                    Y = new OnnxEdge("output"),
                }),
            outputType: OnnxTensorType.Create<bool>([new OnnxDimension<long>(4)]));

        VerifyUnaryBooleanMapping(
            model,
            "torch.logical_not(input)",
            "Not",
            inputValues,
            expected);
    }

    [Fact]
    public void LogicalNotCastsNumericInputToBooleanLikeTorchLib()
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_logical_not.
        // ONNX Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (Cast and Not).
        var inputValues = new[] { 0f, 1f, -2f, float.NaN };
        var expected = new[] { true, false, false, false };
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.logical_not(input); }";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            source,
            CompilerTestSource.Float32("input")));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal(CompilerElementType.Float32,
            Assert.IsType<CompilerTensorType>(Assert.Single(tree.Value!.Inputs).Type).ElementType);
        Assert.Equal(["Cast", "Not"], tree.Value.Operations
            .OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Descriptor.Name));

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Cast", "Not"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal(expected, ExecuteOnnxUnary(emitted.Value, inputValues));

        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedUnaryModule(generated, inputValues));
    }

    [Theory]
    [InlineData("logical_and", "And", "left.logical_and(right)")]
    [InlineData("logical_or", "Or", "torch.logical_or(left, right)")]
    [InlineData("logical_xor", "Xor", "left.logical_xor(right)")]
    public void LogicalBinaryCastsNumericTensorInputsToBooleanLikeTorchLib(
        string torchName,
        string onnxName,
        string expression)
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_logical_and/or/xor.
        // ONNX Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (Cast, And, Or, Xor).
        var leftValues = new[] { 0f, 1f, -2f, float.NaN, 0f, 3f };
        var rightValues = new[] { 0f, 4f, 0f };
        bool IsTruthy(float value) => value != 0f;
        var expected = new bool[leftValues.Length];
        for (var index = 0; index < expected.Length; index++)
        {
            var left = IsTruthy(leftValues[index]);
            var right = IsTruthy(rightValues[index % rightValues.Length]);
            expected[index] = torchName switch
            {
                "logical_and" => left && right,
                "logical_or" => left || right,
                _ => left ^ right,
            };
        }

        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return {expression}; }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            source,
            CompilerTestSource.Float32("left"),
            CompilerTestSource.Float32("right")));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal(
            ["Cast", "Cast", onnxName],
            tree.Value!.Operations.OfType<CompilerOnnxStep>().Select(static operation => operation.Descriptor.Name));

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(
            ["Cast", "Cast", onnxName],
            emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal(expected, ExecuteOnnx(emitted.Value, leftValues, rightValues));

        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedModule(generated, leftValues, rightValues, emitted.Value));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = torchName switch
        {
            "logical_and" => global::TorchSharp.torch.logical_and(eagerLeft, eagerRight),
            "logical_or" => global::TorchSharp.torch.logical_or(eagerLeft, eagerRight),
            _ => global::TorchSharp.torch.logical_xor(eagerLeft, eagerRight),
        };
        Assert.Equal(expected, eagerOutput.data<bool>().ToArray());
    }

    [Fact]
    public void IsNaNMappingIsBidirectionalAndMatchesOnnxRuntime()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (isnan), exercised by ops_test.py::test_output_match_opinfo_.
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/isnan_test.cc (IsNaNFloat9, IsNaNDouble9).
        var inputValues = new[] { float.NaN, 0f, float.PositiveInfinity, -1f };
        var expected = new[] { true, false, false, false };
        var model = CreateUnaryModel(
            inputType: OnnxTensorType.Create<float>([new OnnxDimension<long>(4)]),
            node: new Onnxify.IsNaN(
                "isnan",
                new Onnxify.IsNaNInputOutputOptions
                {
                    X = new OnnxEdge("input"),
                    Y = new OnnxEdge("output"),
                }),
            outputType: OnnxTensorType.Create<bool>([new OnnxDimension<long>(4)]));

        VerifyUnaryBooleanMapping(
            model,
            "torch.isnan(input)",
            "IsNaN",
            inputValues,
            expected);
    }

    [Theory]
    [InlineData("IsNaN")]
    [InlineData("IsInf")]
    public void Float64ClassificationMappingsMatchOnnxRuntimeAndTorchSharp(string opType)
    {
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/isnan_test.cc (IsNaNDouble9) and isinf_test.cc (Float64 cases).
        var inputValues = new[] { double.NegativeInfinity, 0d, double.PositiveInfinity, double.NaN };
        var expected = opType == "IsNaN"
            ? new[] { false, false, false, true }
            : new[] { true, false, true, false };
        var model = CreateTypedUnaryModel(opType, "Float64");

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var importedStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(opType, importedStep.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, importedStep.Descriptor.Capability);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedUnaryModule(generated, inputValues));
        Assert.Equal(expected, ExecuteOnnxUnary(model, inputValues));

        var sourceCall = opType == "IsNaN" ? "torch.isnan(input)" : "torch.isinf(input)";
        var scanned = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {sourceCall}; }}",
            CompilerTestSource.Float64("input")));
        Assert.True(scanned.IsSuccess, FormatDiagnostics(scanned.Diagnostics));
        Assert.Equal(importedStep.Descriptor, Assert.IsType<CompilerOnnxStep>(Assert.Single(scanned.Value!.Operations)).Descriptor);
        var emitted = Compiler.GenerateOnnx(scanned.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(opType, Assert.Single(emitted.Value!.Graph.Nodes).OpType);

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = opType == "IsNaN"
            ? global::TorchSharp.torch.isnan(eagerInput)
            : global::TorchSharp.torch.isinf(eagerInput);
        Assert.Equal(expected, eagerOutput.data<bool>().ToArray());
    }

    [Fact]
    public void IsFiniteCompositeMappingIsBidirectionalAndMatchesOnnxRuntime()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_isfinite (And(Not(IsInf), Not(IsNaN))).
        // ONNX Runtime: tensor/isinf_test.cc and tensor/isnan_test.cc, plus math/element_wise_ops_test.cc (Not/And).
        var values = new[] { float.NegativeInfinity, -1f, 0f, float.PositiveInfinity, float.NaN };
        var expected = new[] { false, true, true, false, false };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>([new OnnxDimension<long>(5)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var inf = model.Graph.AddValue("inf", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var notInf = model.Graph.AddValue("not_inf", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var nan = model.Graph.AddValue("nan", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var notNan = model.Graph.AddValue("not_nan", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        model.Graph.AddNode(new Onnxify.IsInf("isinf", new Onnxify.IsInfInputOutputOptions { X = new OnnxEdge(input.Name), Y = inf }));
        model.Graph.AddNode(new Onnxify.Not("notinf", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(inf.Name), Y = notInf }));
        model.Graph.AddNode(new Onnxify.IsNaN("isnan", new Onnxify.IsNaNInputOutputOptions { X = new OnnxEdge(input.Name), Y = nan }));
        model.Graph.AddNode(new Onnxify.Not("notnan", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(nan.Name), Y = notNan }));
        model.Graph.AddNode(new Onnxify.And("and", new Onnxify.AndInputOutputOptions { A = new OnnxEdge(notInf.Name), B = new OnnxEdge(notNan.Name), C = new OnnxEdge(output.Name) }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var step = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("IsFinite", step.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, step.Descriptor.Capability);
        var source = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(source.IsSuccess, FormatDiagnostics(source.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedUnaryModule(source, values));

        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(
            "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.isfinite(input); }"));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        Assert.Equal(step.Descriptor, Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations)).Descriptor);
        var emitted = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["IsInf", "Not", "IsNaN", "Not", "And"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal(expected, ExecuteOnnxUnary(emitted.Value, values));

        var doubleValues = new[] { double.NegativeInfinity, -1d, 0d, double.PositiveInfinity, double.NaN };
        var doubleModel = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var doubleInput = doubleModel.Graph.AddInput("input", OnnxTensorType.Create<double>([new OnnxDimension<long>(5)]));
        var doubleOutput = doubleModel.Graph.AddOutput("output", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var doubleInf = doubleModel.Graph.AddValue("inf", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var doubleNotInf = doubleModel.Graph.AddValue("not_inf", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var doubleNan = doubleModel.Graph.AddValue("nan", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        var doubleNotNan = doubleModel.Graph.AddValue("not_nan", OnnxTensorType.Create<bool>([new OnnxDimension<long>(5)]));
        doubleModel.Graph.AddNode(new Onnxify.IsInf("isinf", new Onnxify.IsInfInputOutputOptions { X = new OnnxEdge(doubleInput.Name), Y = doubleInf }));
        doubleModel.Graph.AddNode(new Onnxify.Not("notinf", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(doubleInf.Name), Y = doubleNotInf }));
        doubleModel.Graph.AddNode(new Onnxify.IsNaN("isnan", new Onnxify.IsNaNInputOutputOptions { X = new OnnxEdge(doubleInput.Name), Y = doubleNan }));
        doubleModel.Graph.AddNode(new Onnxify.Not("notnan", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(doubleNan.Name), Y = doubleNotNan }));
        doubleModel.Graph.AddNode(new Onnxify.And("and", new Onnxify.AndInputOutputOptions { A = new OnnxEdge(doubleNotInf.Name), B = new OnnxEdge(doubleNotNan.Name), C = new OnnxEdge(doubleOutput.Name) }));

        var importedDouble = Compiler.CreateTreeFromOnnx(doubleModel);
        Assert.True(importedDouble.IsSuccess, FormatDiagnostics(importedDouble.Diagnostics));
        var generatedDouble = Compiler.GenerateSourceCode(importedDouble.Value!);
        Assert.True(generatedDouble.IsSuccess, FormatDiagnostics(generatedDouble.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedUnaryModule(generatedDouble, doubleValues));
        using (var eagerInput = global::TorchSharp.torch.tensor(doubleValues, [5L], dtype: global::TorchSharp.torch.ScalarType.Float64))
        using (var eagerOutput = global::TorchSharp.torch.isfinite(eagerInput))
        {
            Assert.Equal(expected, eagerOutput.data<bool>().ToArray());
        }
        Assert.Equal(expected, ExecuteOnnxUnary(doubleModel, doubleValues));
    }

    [Fact]
    public void IsFiniteFloat16ImportsGeneratesAndMatchesOnnxRuntimeAndTorchSharp()
    {
        var values = new[] { float.NegativeInfinity, -1f, 0f, float.PositiveInfinity, float.NaN };
        var expected = new[] { false, true, true, false, false };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>([new OnnxDimension<long>(values.Length)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>([new OnnxDimension<long>(values.Length)]));
        var inf = model.Graph.AddValue("inf", OnnxTensorType.Create<bool>([new OnnxDimension<long>(values.Length)]));
        var notInf = model.Graph.AddValue("not_inf", OnnxTensorType.Create<bool>([new OnnxDimension<long>(values.Length)]));
        var nan = model.Graph.AddValue("nan", OnnxTensorType.Create<bool>([new OnnxDimension<long>(values.Length)]));
        var notNan = model.Graph.AddValue("not_nan", OnnxTensorType.Create<bool>([new OnnxDimension<long>(values.Length)]));
        model.Graph.AddNode(new Onnxify.IsInf("isinf", new Onnxify.IsInfInputOutputOptions { X = new OnnxEdge(input.Name), Y = inf }));
        model.Graph.AddNode(new Onnxify.Not("notinf", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(inf.Name), Y = notInf }));
        model.Graph.AddNode(new Onnxify.IsNaN("isnan", new Onnxify.IsNaNInputOutputOptions { X = new OnnxEdge(input.Name), Y = nan }));
        model.Graph.AddNode(new Onnxify.Not("notnan", new Onnxify.NotInputOutputOptions { X = new OnnxEdge(nan.Name), Y = notNan }));
        model.Graph.AddNode(new Onnxify.And("and", new Onnxify.AndInputOutputOptions { A = new OnnxEdge(notInf.Name), B = new OnnxEdge(notNan.Name), C = new OnnxEdge(output.Name) }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var step = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("IsFinite", step.Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedHalfBooleanUnaryModule(generated, values, model));

        using var eagerInput = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.isfinite(eagerInput);
        Assert.Equal(expected, eagerOutput.data<bool>().ToArray());

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["IsInf", "Not", "IsNaN", "Not", "And"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal(expected, ExecuteOnnxHalfBooleanUnary(emitted.Value, values));
    }

    [Fact]
    public void TorchSignbitRemainsUnsupportedBecausePointwiseComparisonLosesSignBit()
    {
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.signbit(input); }";
        var tree = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.DoesNotContain(tree.Value!.Operations.OfType<CompilerOnnxStep>(),
            static operation => operation.Descriptor.Name == "Signbit");
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.False(emitted.IsSuccess);
        var diagnostic = Assert.Single(emitted.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);

        var values = new[]
        {
            -0f,
            0f,
            BitConverter.Int32BitsToSingle(unchecked((int)0xFFC00000)),
            BitConverter.Int32BitsToSingle(0x7FC00000),
        };
        using var eagerInput = global::TorchSharp.torch.tensor(values);
        using var eagerOutput = global::TorchSharp.torch.signbit(eagerInput);
        var expected = eagerOutput.data<bool>().ToArray();
        Assert.Equal([true, false, true, false], expected);
    }

    [Theory]
    [InlineData("right")]
    [InlineData("right, 1e-5")]
    [InlineData("right, 1e-5, 1e-8")]
    [InlineData("right, 1e-5, 1e-8, false")]
    public void IsCloseCompositeMappingMatchesDefaultTorchSharpSemantics(string arguments)
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_isclose; corrected with Equal/Or for matching infinities.
        // ONNX Runtime: element_wise_ops_test.cc (Sub, Abs, Mul, Add, LessOrEqual, Equal, Or).
        var leftValues = new[] { 100f, 2f, float.NegativeInfinity, 10f, 0f, float.NaN };
        var rightValues = new[] { 100.0005f, 2.01f, float.NegativeInfinity, 10f, 1e-9f, float.NaN };
        var expected = new[] { true, false, true, true, true, false };
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return left.isclose({arguments}); }}";
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            source,
            CompilerTestSource.Float32("left"),
            CompilerTestSource.Float32("right")));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var emitted = Compiler.GenerateOnnx(torchTree.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "CastLike", "Sub", "Abs", "Abs", "Mul", "Add", "LessOrEqual", "Equal", "Or"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal(expected, ExecuteOnnx(emitted.Value, leftValues, rightValues));

        var imported = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var step = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("IsClose", step.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, step.Descriptor.Capability);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedModule(generated, leftValues, rightValues, emitted.Value));

        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [2L, 3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eager = left.isclose(right, 1e-5, 1e-8, false);
        Assert.Equal(expected, eager.data<bool>().ToArray());
    }

    [Theory]
    [InlineData("right, tolerance")]
    [InlineData("right, 2e-5")]
    [InlineData("right, 1e-5, 2e-8")]
    [InlineData("right, 1e-5, 1e-8, true")]
    public void IsCloseRejectsUnsupportedParametersWithSourceSpan(string arguments)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right, double tolerance) {{ return left.isclose({arguments}); }}";

        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Span is not null
            && diagnostic.Message.Contains("rtol=1e-5, atol=1e-8, and equal_nan=false", StringComparison.Ordinal));
    }

    [Fact]
    public void IsCloseFloat16UsesInputTypedTolerancesAndMatchesTorchSharpAndOnnxRuntime()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<Half>([4, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<Half>([1, 4]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>([4, 4]));
        model.Graph.AddNode(new OnnxNode(
            "isclose",
            "IsClose",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(left.Name), new OnnxEdge(right.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(
            ["CastLike", "CastLike", "Sub", "Abs", "Abs", "Mul", "Add", "LessOrEqual", "Equal", "Or"],
            emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var leftValues = new[] { (Half)100f, Half.NaN, (Half)0f, (Half)0f };
        var rightValues = new[] { (Half)100f, (Half)100.0625f, (Half)0f, Half.Epsilon };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues.Select(static value => (float)value).ToArray(), [4L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues.Select(static value => (float)value).ToArray(), [1L, 4L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = eagerLeft.isclose(eagerRight, 1e-5, 1e-8, false);
        var expected = eagerOutput.data<bool>().ToArray();
        Assert.Equal(
            [true, false, false, false, false, false, false, false, false, false, true, false, false, false, true, false],
            expected);
        Assert.Equal(expected, ExecuteOnnxHalfBooleanBroadcast(emitted.Value, leftValues, rightValues));

        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("IsClose", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(roundTrip.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedHalfBooleanBroadcast(generated, leftValues, rightValues, emitted.Value));
    }

    [Theory]
    [InlineData("IsFinite", true)]
    [InlineData("Heaviside", false)]
    [InlineData("XLogY", false)]
    [InlineData("Logit", false)]
    [InlineData("IsClose", true)]
    public void FloatingPointCompositesRejectIntegerInputs(string operationName, bool booleanOutput)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(2) };
        var inputCount = operationName is "IsFinite" or "Logit" ? 1 : 2;
        var inputs = Enumerable.Range(0, inputCount)
            .Select(index => model.Graph.AddInput($"input{index}", OnnxTensorType.Create<int>(shape)))
            .ToArray();
        var output = model.Graph.AddOutput(
            "output",
            booleanOutput ? OnnxTensorType.Create<bool>(shape) : OnnxTensorType.Create<int>(shape));
        model.Graph.AddNode(new OnnxNode(
            $"unsupported_{operationName.ToLowerInvariant()}",
            operationName,
            "com.onnxify.compiler",
            string.Empty,
            inputs.Select(static input => (IOnnxGraphEdge)new OnnxEdge(input.Name)),
            [new OnnxEdge(output.Name)],
            []));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("Float32/Float64", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("IsFinite", "Float32", "Int32")]
    [InlineData("IsClose", "Float32", "Int32")]
    [InlineData("Heaviside", "Float32", "Boolean")]
    [InlineData("XLogY", "Float32", "Boolean")]
    [InlineData("Logit", "Float32", "Boolean")]
    public void FloatingPointCompositesRejectMismatchedOutputElementTypes(
        string operationName,
        string inputTypeName,
        string outputTypeName)
    {
        static OnnxTensorType TensorType(string elementTypeName, OnnxDimension[] dimensions) => elementTypeName switch
        {
            "Boolean" => OnnxTensorType.Create<bool>(dimensions),
            "Float32" => OnnxTensorType.Create<float>(dimensions),
            "Int32" => OnnxTensorType.Create<int>(dimensions),
            _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName), elementTypeName, null),
        };

        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(2) };
        var inputType = TensorType(inputTypeName, shape);
        var outputType = TensorType(outputTypeName, shape);
        var inputCount = operationName is "IsFinite" or "Logit" ? 1 : 2;
        var inputs = Enumerable.Range(0, inputCount)
            .Select(index => model.Graph.AddInput($"input{index}", inputType))
            .ToArray();
        var output = model.Graph.AddOutput("output", outputType);
        model.Graph.AddNode(new OnnxNode(
            $"mismatched_{operationName.ToLowerInvariant()}_output",
            operationName,
            "com.onnxify.compiler",
            string.Empty,
            inputs.Select(static input => (IOnnxGraphEdge)new OnnxEdge(input.Name)),
            [new OnnxEdge(output.Name)],
            []));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type", StringComparison.Ordinal));
    }

    [Fact]
    public void IsInfMappingIsBidirectionalAndMatchesOnnxRuntime()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (isinf), exercised by ops_test.py::test_output_match_opinfo_.
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/isinf_test.cc (IsInfTest.test_isinf_float10, IsInfTest.test_isinf_positive_float10, IsInfTest.test_isinf_negative_float10).
        var inputValues = new[] { float.NegativeInfinity, -1f, float.PositiveInfinity, float.NaN };
        var expected = new[] { true, false, true, false };
        var model = CreateUnaryModel(
            inputType: OnnxTensorType.Create<float>([new OnnxDimension<long>(4)]),
            node: new Onnxify.IsInf(
                "isinf",
                new Onnxify.IsInfInputOutputOptions
                {
                    X = new OnnxEdge("input"),
                    Y = new OnnxEdge("output"),
                }),
            outputType: OnnxTensorType.Create<bool>([new OnnxDimension<long>(4)]));

        VerifyUnaryBooleanMapping(
            model,
            "torch.isinf(input)",
            "IsInf",
            inputValues,
            expected);
    }

    [Fact]
    public void IsInfSignSpecificMappingsPreserveOnnxAttributes()
    {
        // Torch converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (isposinf, isneginf).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/isinf_test.cc (IsInfTest.test_isinf_positive_float10, IsInfTest.test_isinf_negative_float10).
        var inputValues = new[] { float.NegativeInfinity, -1f, float.PositiveInfinity, float.NaN };
        var cases = new[]
        {
            (Name: "isposinf", Call: "torch.isposinf(input)", Negative: 0L, Positive: 1L, Expected: new[] { false, false, true, false }),
            (Name: "isneginf", Call: "torch.isneginf(input)", Negative: 1L, Positive: 0L, Expected: new[] { true, false, false, false }),
        };

        foreach (var testCase in cases)
        {
            var model = CreateUnaryModel(
                inputType: OnnxTensorType.Create<float>([new OnnxDimension<long>(4)]),
                node: new Onnxify.IsInf(
                    testCase.Name,
                    new Onnxify.IsInfInputOutputOptions
                    {
                        X = new OnnxEdge("input"),
                        DetectNegative = testCase.Negative,
                        DetectPositive = testCase.Positive,
                        Y = new OnnxEdge("output"),
                    }),
                outputType: OnnxTensorType.Create<bool>([new OnnxDimension<long>(4)]));

            VerifyUnaryBooleanMapping(
                model,
                testCase.Call,
                "IsInf",
                inputValues,
                testCase.Expected);
        }
    }

    private static OnnxModel CreateUnaryModel(OnnxTensorType inputType, OnnxNode node, OnnxTensorType outputType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        model.Graph.AddInput("input", inputType);
        model.Graph.AddOutput("output", outputType);
        model.Graph.AddNode(node);
        return model;
    }

    private static bool[] ExecuteOnnxHalfBooleanUnary(OnnxModel model, float[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-half-bool-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var input = inputValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var output = new bool[inputValues.Length];
            using var inputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, input, TensorElementType.Float16, [input.Length], input.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<bool>(
                OrtMemoryInfo.DefaultInstance, output, TensorElementType.Bool, [output.Length], output.Length * sizeof(bool));
            session.Run(["input"], [inputBuffer], ["output"], [outputBuffer]);
            return output;
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static bool[] ExecuteOnnxHalfBooleanBroadcast(OnnxModel model, Half[] leftValues, Half[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-half-bool-broadcast-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var left = leftValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)(float)value).ToArray();
            var right = rightValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)(float)value).ToArray();
            var output = new bool[leftValues.Length * rightValues.Length];
            using var leftBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, left, TensorElementType.Float16, [left.Length, 1], left.Length * sizeof(ushort));
            using var rightBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, right, TensorElementType.Float16, [1, right.Length], right.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<bool>(
                OrtMemoryInfo.DefaultInstance, output, TensorElementType.Bool, [leftValues.Length, rightValues.Length], output.Length * sizeof(bool));
            session.Run(["left", "right"], [leftBuffer, rightBuffer], ["output"], [outputBuffer]);
            return output;
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static bool[] ExecuteGeneratedHalfBooleanBroadcast(
        CompilerResult<IFile[]> generated,
        Half[] leftValues,
        Half[] rightValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.HalfBooleanBroadcast{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "isclose_half", weightsModel);
        using var left = global::TorchSharp.torch.tensor(leftValues.Select(static value => (float)value).ToArray(), [leftValues.Length, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var right = global::TorchSharp.torch.tensor(rightValues.Select(static value => (float)value).ToArray(), [1L, rightValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<bool>().ToArray();
    }

    private static bool[] ExecuteGeneratedHalfBooleanUnaryModule(
        CompilerResult<IFile[]> generated,
        float[] inputValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.HalfBoolean{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "isfinite_half", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<bool>().ToArray();
    }

    private static void VerifyUnaryBooleanMapping<TInput>(
        OnnxModel model,
        string torchExpression,
        string onnxName,
        TInput[] inputValues,
        bool[] expected)
    {
        var onnxTree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var onnxStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(onnxTree.Value!.Operations));
        Assert.Equal(onnxName, onnxStep.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, onnxStep.Descriptor.Capability);
        var generatedSource = Compiler.GenerateSourceCode(onnxTree.Value);
        Assert.True(generatedSource.IsSuccess, FormatDiagnostics(generatedSource.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedUnaryModule(generatedSource, inputValues));

        var torchSource = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {torchExpression}; }}";
        var sourceElementType = typeof(TInput) switch
        {
            Type type when type == typeof(bool) => CompilerElementType.Boolean,
            Type type when type == typeof(double) => CompilerElementType.Float64,
            _ => CompilerElementType.Float32,
        };
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            torchSource,
            ("input", sourceElementType)));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchStep = Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations));
        Assert.Equal(onnxStep.Descriptor, torchStep.Descriptor);
        var emittedModel = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emittedModel.IsSuccess, FormatDiagnostics(emittedModel.Diagnostics));
        Assert.Equal(onnxName, Assert.Single(emittedModel.Value!.Graph.Nodes).OpType);
        Assert.Equal(expected, ExecuteOnnxUnary(emittedModel.Value, inputValues));
    }

    private static OnnxModel CreateModel(string opType, bool isLogical)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var leftShape = new OnnxDimension[] { new OnnxDimension<long>(2), new OnnxDimension<long>(3) };
        var rightShape = new OnnxDimension[] { new OnnxDimension<long>(3) };
        var leftType = isLogical ? OnnxTensorType.Create<bool>(leftShape) : OnnxTensorType.Create<float>(leftShape);
        var rightType = isLogical ? OnnxTensorType.Create<bool>(rightShape) : OnnxTensorType.Create<float>(rightShape);
        var left = model.Graph.AddInput("left", leftType);
        var right = model.Graph.AddInput("right", rightType);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>(leftShape));
        var leftEdge = new OnnxEdge(left.Name);
        var rightEdge = new OnnxEdge(right.Name);
        var outputEdge = new OnnxEdge(output.Name);
        if (opType == "NotEqual")
        {
            var equal = model.Graph.AddValue("equal", OnnxTensorType.Create<bool>(leftShape));
            model.Graph.AddNode(new Onnxify.Equal("pointwise_equal", new Onnxify.EqualInputOutputOptions
            {
                A = leftEdge,
                B = rightEdge,
                C = equal,
            }));
            model.Graph.AddNode(new Onnxify.Not("pointwise_not", new Onnxify.NotInputOutputOptions
            {
                X = new OnnxEdge(equal.Name),
                Y = outputEdge,
            }));
        }
        else
        {
            var node = CreateNode(opType, leftEdge, rightEdge, outputEdge);
            model.Graph.AddNode(node);
        }
        return model;
    }

    private static OnnxModel CreateTypedComparisonModel(
        string opType,
        CompilerElementType leftElementType,
        CompilerElementType rightElementType)
    {
        static OnnxTensorType TensorType(CompilerElementType elementType, OnnxDimension[] dimensions) => elementType switch
        {
            CompilerElementType.Float16 => OnnxTensorType.Create<Half>(dimensions),
            CompilerElementType.Float32 => OnnxTensorType.Create<float>(dimensions),
            CompilerElementType.Float64 => OnnxTensorType.Create<double>(dimensions),
            CompilerElementType.BFloat16 => OnnxTensorType.Create<Onnxify.Data.Numerics.BFloat16>(dimensions),
            CompilerElementType.Int8 => OnnxTensorType.Create<sbyte>(dimensions),
            CompilerElementType.Int16 => OnnxTensorType.Create<short>(dimensions),
            CompilerElementType.Int32 => OnnxTensorType.Create<int>(dimensions),
            CompilerElementType.Int64 => OnnxTensorType.Create<long>(dimensions),
            CompilerElementType.UInt8 => OnnxTensorType.Create<byte>(dimensions),
            CompilerElementType.UInt16 => OnnxTensorType.Create<ushort>(dimensions),
            CompilerElementType.UInt32 => OnnxTensorType.Create<uint>(dimensions),
            CompilerElementType.UInt64 => OnnxTensorType.Create<ulong>(dimensions),
            CompilerElementType.Boolean => OnnxTensorType.Create<bool>(dimensions),
            _ => throw new ArgumentOutOfRangeException(nameof(elementType), elementType, "Unsupported comparison test fixture type."),
        };

        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var left = model.Graph.AddInput("left", TensorType(leftElementType, dimensions));
        var right = model.Graph.AddInput("right", TensorType(rightElementType, dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>(dimensions));
        var leftEdge = new OnnxEdge(left.Name);
        var rightEdge = new OnnxEdge(right.Name);
        var outputEdge = new OnnxEdge(output.Name);
        if (opType == "NotEqual")
        {
            var equal = model.Graph.AddValue("equal", OnnxTensorType.Create<bool>(dimensions));
            model.Graph.AddNode(new Onnxify.Equal("pointwise_equal", new Onnxify.EqualInputOutputOptions
            {
                A = leftEdge,
                B = rightEdge,
                C = equal,
            }));
            model.Graph.AddNode(new Onnxify.Not("pointwise_not", new Onnxify.NotInputOutputOptions
            {
                X = new OnnxEdge(equal.Name),
                Y = outputEdge,
            }));
        }
        else
        {
            model.Graph.AddNode(CreateNode(opType, leftEdge, rightEdge, outputEdge));
        }
        return model;
    }

    private static OnnxModel CreateTypedUnaryModel(
        string opType,
        string elementTypeName,
        int length = 4,
        string? outputElementTypeName = null)
    {
        static OnnxTensorType TensorType(string elementTypeName, OnnxDimension[] dimensions) => elementTypeName switch
        {
            "Boolean" => OnnxTensorType.Create<bool>(dimensions),
            "Float16" => OnnxTensorType.Create<Half>(dimensions),
            "Float32" => OnnxTensorType.Create<float>(dimensions),
            "Float64" => OnnxTensorType.Create<double>(dimensions),
            "BFloat16" => OnnxTensorType.Create<Onnxify.Data.Numerics.BFloat16>(dimensions),
            "Int8" => OnnxTensorType.Create<sbyte>(dimensions),
            "Int16" => OnnxTensorType.Create<short>(dimensions),
            "Int32" => OnnxTensorType.Create<int>(dimensions),
            "Int64" => OnnxTensorType.Create<long>(dimensions),
            "UInt8" => OnnxTensorType.Create<byte>(dimensions),
            "UInt16" => OnnxTensorType.Create<ushort>(dimensions),
            "UInt32" => OnnxTensorType.Create<uint>(dimensions),
            "UInt64" => OnnxTensorType.Create<ulong>(dimensions),
            _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName), elementTypeName, "Unsupported unary test fixture type."),
        };

        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new OnnxDimension[] { new OnnxDimension<long>(length) };
        var inputType = TensorType(elementTypeName, dimensions);
        var input = model.Graph.AddInput("input", inputType);
        var outputType = outputElementTypeName is not null
            ? TensorType(outputElementTypeName, dimensions)
            : opType is "IsNaN" or "IsInf"
                ? OnnxTensorType.Create<bool>(dimensions)
                : inputType;
        var output = model.Graph.AddOutput("output", outputType);
        var inputEdge = new OnnxEdge(input.Name);
        var outputEdge = new OnnxEdge(output.Name);
        var nodeType = typeof(Onnxify.Abs).Assembly.GetType($"Onnxify.{opType}", throwOnError: false)
            ?? throw new InvalidOperationException($"Generated ONNX node type '{opType}' was not found.");
        var createNodeMethod = typeof(OnnxNodeFactory).GetMethod(nameof(OnnxNodeFactory.Create))
            ?? throw new InvalidOperationException("The ONNX node factory method was not found.");
        var createNode = createNodeMethod.MakeGenericMethod(nodeType);
        var genericNode = new OnnxNode(
            name: "unary",
            opType: opType,
            domain: string.Empty,
            docString: string.Empty,
            inputs: [inputEdge],
            outputs: [outputEdge],
            attributes: []
        );
        var node = createNode.Invoke(null, [genericNode]) as OnnxNode
            ?? throw new InvalidOperationException($"The ONNX node factory did not return a '{opType}' node.");
        model.Graph.AddNode(node);
        return model;
    }

    private static OnnxModel CreateTypedWhereModel(string invalidCase, string conditionTypeName, string valueTypeName)
    {
        static OnnxTensorType TensorType(string name, OnnxDimension[] dimensions) => name switch
        {
            "Boolean" => OnnxTensorType.Create<bool>(dimensions),
            "Float16" => OnnxTensorType.Create<Half>(dimensions),
            "Float32" => OnnxTensorType.Create<float>(dimensions),
            "Float64" => OnnxTensorType.Create<double>(dimensions),
            "Int64" => OnnxTensorType.Create<long>(dimensions),
            "Int32" => OnnxTensorType.Create<int>(dimensions),
            "UInt8" => OnnxTensorType.Create<byte>(dimensions),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unsupported Where test fixture type."),
        };

        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var condition = model.Graph.AddInput("condition", TensorType(conditionTypeName, shape));
        var x = model.Graph.AddInput("x", TensorType(valueTypeName, shape));
        var y = model.Graph.AddInput("y", TensorType(invalidCase == "BranchMismatch" ? "Float32" : valueTypeName, shape));
        var outputType = TensorType(invalidCase == "BranchMismatch" ? "Int32" : valueTypeName, shape);
        var output = model.Graph.AddOutput("output", outputType);
        model.Graph.AddNode(new Onnxify.Where("where", new Onnxify.WhereInputOutputOptions
        {
            Condition = new OnnxEdge(condition.Name),
            X = new OnnxEdge(x.Name),
            Y = new OnnxEdge(y.Name),
            Output = new OnnxEdge(output.Name),
        }));
        return model;
    }

    private static int[] ExecuteGeneratedInt32Where(
        CompilerResult<IFile[]> generated,
        bool[] conditionValues,
        int[] xValues,
        int[] yValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int32Where{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "where");
        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var x = global::TorchSharp.torch.tensor(xValues, [xValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var y = global::TorchSharp.torch.tensor(yValues, [yValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [condition, x, y])!;
        return output.data<int>().ToArray();
    }

    private static int[] ExecuteOnnxInt32Where(OnnxModel model, bool[] conditionValues, int[] xValues, int[] yValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-int32-where-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<bool>(conditionValues, [conditionValues.Length])),
                NamedOnnxValue.CreateFromTensor("x", new DenseTensor<int>(xValues, [xValues.Length])),
                NamedOnnxValue.CreateFromTensor("y", new DenseTensor<int>(yValues, [yValues.Length])),
            ]);
            return outputs.Single().AsTensor<int>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static long[] ExecuteGeneratedInt64Where(
        CompilerResult<IFile[]> generated,
        bool[] conditionValues,
        long[] xValues,
        long[] yValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int64Where{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "where");
        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var x = global::TorchSharp.torch.tensor(xValues, [xValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var y = global::TorchSharp.torch.tensor(yValues, [yValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [condition, x, y])!;
        return output.data<long>().ToArray();
    }

    private static long[] ExecuteOnnxInt64Where(OnnxModel model, bool[] conditionValues, long[] xValues, long[] yValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-int64-where-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<bool>(conditionValues, [conditionValues.Length])),
                NamedOnnxValue.CreateFromTensor("x", new DenseTensor<long>(xValues, [xValues.Length])),
                NamedOnnxValue.CreateFromTensor("y", new DenseTensor<long>(yValues, [yValues.Length])),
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

    private static byte[] ExecuteGeneratedUInt8Where(
        CompilerResult<IFile[]> generated,
        bool[] conditionValues,
        byte[] xValues,
        byte[] yValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.UInt8Where{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "where");
        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var x = global::TorchSharp.torch.tensor(xValues, [xValues.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var y = global::TorchSharp.torch.tensor(yValues, [yValues.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [condition, x, y])!;
        return output.data<byte>().ToArray();
    }

    private static byte[] ExecuteOnnxUInt8Where(OnnxModel model, bool[] conditionValues, byte[] xValues, byte[] yValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-uint8-where-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<bool>(conditionValues, [conditionValues.Length])),
                NamedOnnxValue.CreateFromTensor("x", new DenseTensor<byte>(xValues, [xValues.Length])),
                NamedOnnxValue.CreateFromTensor("y", new DenseTensor<byte>(yValues, [yValues.Length])),
            ]);
            return outputs.Single().AsTensor<byte>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static float[] ExecuteWhereScalarOnnx(OnnxModel model, bool[] conditionValues, float[] valueValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-where-scalar-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<bool>(conditionValues, [conditionValues.Length])),
                NamedOnnxValue.CreateFromTensor("values", new DenseTensor<float>(valueValues, [valueValues.Length])),
            ]);
            return outputs.Single().AsTensor<float>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static float[] ExecuteGeneratedMaskedFill(
        CompilerResult<IFile[]> generated,
        bool[] conditionValues,
        float[] valueValues)
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.MaskedFill{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "values");
        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var values = global::TorchSharp.torch.tensor(valueValues, [valueValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [values, condition])!;
        return output.data<float>().ToArray();
    }

    private static double[] ExecuteGeneratedFloat64Where(
        CompilerResult<IFile[]> generated,
        bool[] conditionValues,
        double[] xValues,
        double[] yValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float64Where{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "where");
        using var condition = global::TorchSharp.torch.tensor(conditionValues, [conditionValues.Length], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var x = global::TorchSharp.torch.tensor(xValues, [xValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var y = global::TorchSharp.torch.tensor(yValues, [yValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [condition, x, y])!;
        return output.data<double>().ToArray();
    }

    private static double[] ExecuteOnnxFloat64Where(OnnxModel model, bool[] conditionValues, double[] xValues, double[] yValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-float64-where-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<bool>(conditionValues, [conditionValues.Length])),
                NamedOnnxValue.CreateFromTensor("x", new DenseTensor<double>(xValues, [xValues.Length])),
                NamedOnnxValue.CreateFromTensor("y", new DenseTensor<double>(yValues, [yValues.Length])),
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

    private static int[] ExecuteOnnxInt32Unary(OnnxModel model, int[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-int32-unary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<int>(inputValues, [inputValues.Length])),
            ]);
            return outputs.Single().AsTensor<int>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static double[] ExecuteOnnxFloat64Unary(OnnxModel model, double[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-float64-unary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<double>(inputValues, [inputValues.Length])),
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

    private static double[] ExecuteGeneratedFloat64Unary(CompilerResult<IFile[]> generated, double[] inputValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float64Unary{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "unary");
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<double>().ToArray();
    }

    private static float[] ExecuteGeneratedFloat32Unary(
        CompilerResult<IFile[]> generated,
        float[] inputValues,
        global::TorchSharp.torch.ScalarType inputType)
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float32Unary{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "typed_unary");
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: inputType);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<float>().ToArray();
    }

    private static int[] ExecuteGeneratedInt32Unary(CompilerResult<IFile[]> generated, string operationName, int[] inputValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int32Unary{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, operationName);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<int>().ToArray();
    }

    private static OnnxNode CreateNode(string opType, OnnxEdge left, OnnxEdge right, OnnxEdge output)
    {
        var result = opType switch
        {
            "Equal" => (OnnxNode)new Onnxify.Equal("pointwise", new Onnxify.EqualInputOutputOptions { A = left, B = right, C = output }),
            "Greater" => new Onnxify.Greater("pointwise", new Onnxify.GreaterInputOutputOptions { A = left, B = right, C = output }),
            "GreaterOrEqual" => new Onnxify.GreaterOrEqual("pointwise", new Onnxify.GreaterOrEqualInputOutputOptions { A = left, B = right, C = output }),
            "Less" => new Onnxify.Less("pointwise", new Onnxify.LessInputOutputOptions { A = left, B = right, C = output }),
            "LessOrEqual" => new Onnxify.LessOrEqual("pointwise", new Onnxify.LessOrEqualInputOutputOptions { A = left, B = right, C = output }),
            "And" => new Onnxify.And("pointwise", new Onnxify.AndInputOutputOptions { A = left, B = right, C = output }),
            "Or" => new Onnxify.Or("pointwise", new Onnxify.OrInputOutputOptions { A = left, B = right, C = output }),
            "Xor" => new Onnxify.Xor("pointwise", new Onnxify.XorInputOutputOptions { A = left, B = right, C = output }),
            _ => throw new ArgumentOutOfRangeException(nameof(opType), opType, "No typed test node is registered for this operator."),
        };
        return result;
    }

    private static string CreateTorchSource(string torchName)
    {
        var result = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return torch.{torchName}(left, right); }}";
        return result;
    }

    private static TOutput[] Broadcast<TInput, TOutput>(
        TInput[] left,
        TInput[] right,
        Func<TInput, TInput, TOutput> operation)
    {
        var result = new TOutput[left.Length];
        for (var index = 0; index < result.Length; index++)
        {
            result[index] = operation(left[index], right[index % right.Length]);
        }

        return result;
    }

    private static bool[] ExecuteGeneratedModule(CompilerResult<IFile[]> generated, float[] left, float[] right, OnnxModel? weightsModel = null)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.BooleanPointwise{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "pointwise", weightsModel);
        using var leftTensor = global::TorchSharp.torch.tensor(left, [2L, 3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var rightTensor = global::TorchSharp.torch.tensor(
            right,
            right.Length == 6 ? [2L, 3L] : [3L],
            dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [leftTensor, rightTensor])!;
        return output.data<bool>().ToArray();
    }

    private static bool[] ExecuteGeneratedModule(CompilerResult<IFile[]> generated, bool[] left, bool[] right)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.BooleanPointwise{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "pointwise");
        using var leftTensor = global::TorchSharp.torch.tensor(left, [2L, 3L], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var rightTensor = global::TorchSharp.torch.tensor(right, [3L], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [leftTensor, rightTensor])!;
        return output.data<bool>().ToArray();
    }

    private static bool[] ExecuteOnnx(OnnxModel model, float[] left, float[] right)
    {
        return ExecuteOnnx(
            model,
            new DenseTensor<float>(left, [2, 3]),
            right.Length == 6 ? new DenseTensor<float>(right, [2, 3]) : new DenseTensor<float>(right, [3]));
    }

    private static bool[] ExecuteOnnx(OnnxModel model, bool[] left, bool[] right)
    {
        return ExecuteOnnx(model, new DenseTensor<bool>(left, [2, 3]), new DenseTensor<bool>(right, [3]));
    }

    private static bool[] ExecuteOnnxInt32Comparison(OnnxModel model, int[] left, int[] right)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-int32-comparison-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<int>(left, [left.Length])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<int>(right, [right.Length])),
            ]);
            return outputs.Single().AsTensor<bool>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static bool[] ExecuteGeneratedInt32Comparison(CompilerResult<IFile[]> generated, int[] left, int[] right)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.BooleanPointwiseInt32{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "pointwise");
        using var leftTensor = global::TorchSharp.torch.tensor(left, [left.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var rightTensor = global::TorchSharp.torch.tensor(right, [right.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [leftTensor, rightTensor])!;
        return output.data<bool>().ToArray();
    }

    private static bool[] ExecuteGeneratedUInt8Comparison(
        CompilerResult<IFile[]> generated,
        byte[] left,
        byte[] right)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.UInt8Comparison{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "pointwise");
        using var leftTensor = global::TorchSharp.torch.tensor(left, [left.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var rightTensor = global::TorchSharp.torch.tensor(right, [right.Length], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [leftTensor, rightTensor])!;
        return output.data<bool>().ToArray();
    }

    private static bool[] ExecuteGeneratedTypedComparison<T>(
        CompilerResult<IFile[]> generated,
        T[] left,
        T[] right,
        global::TorchSharp.torch.ScalarType scalarType)
        where T : unmanaged
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.TypedComparison{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "pointwise");
        using var leftTensor = CreateComparisonTensor(left, scalarType);
        using var rightTensor = CreateComparisonTensor(right, scalarType);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [leftTensor, rightTensor])!;
        return output.data<bool>().ToArray();
    }

    private static bool[] ExecuteOnnx<T>(OnnxModel model, DenseTensor<T> left, DenseTensor<T> right)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-boolean-pointwise-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", left),
                NamedOnnxValue.CreateFromTensor("right", right),
            ]);
            return results.Single().AsTensor<bool>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static bool[] ExecuteGeneratedUnaryModule<TInput>(CompilerResult<IFile[]> generated, TInput[] inputValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.BooleanUnary{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "boolean_unary");
        using var input = CreateTorchTensor(inputValues);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<bool>().ToArray();
    }

    private static global::TorchSharp.torch.Tensor CreateTorchTensor<TInput>(TInput[] inputValues)
    {
        var result = inputValues switch
        {
            bool[] booleanValues => global::TorchSharp.torch.tensor(
                booleanValues,
                [booleanValues.Length],
                dtype: global::TorchSharp.torch.ScalarType.Bool),
            float[] floatValues => global::TorchSharp.torch.tensor(
                floatValues,
                [floatValues.Length],
                dtype: global::TorchSharp.torch.ScalarType.Float32),
            double[] doubleValues => global::TorchSharp.torch.tensor(
                doubleValues,
                [doubleValues.Length],
                dtype: global::TorchSharp.torch.ScalarType.Float64),
            Onnxify.Data.Numerics.BFloat16[] bfloat16Values => global::TorchSharp.torch.tensor(
                bfloat16Values.Select(static value => value.ToSingle()).ToArray(),
                [bfloat16Values.Length],
                dtype: global::TorchSharp.torch.ScalarType.BFloat16),
            _ => throw new ArgumentException($"Unsupported unary test input type '{typeof(TInput)}'.", nameof(inputValues)),
        };
        return result;
    }

    private static bool[] ExecuteOnnxUnary<TInput>(OnnxModel model, TInput[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-boolean-unary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            NamedOnnxValue input;
            if (inputValues is bool[] booleanValues)
            {
                input = NamedOnnxValue.CreateFromTensor("input", new DenseTensor<bool>(booleanValues, [booleanValues.Length]));
            }
            else if (inputValues is float[] floatValues)
            {
                input = NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(floatValues, [floatValues.Length]));
            }
            else if (inputValues is double[] doubleValues)
            {
                input = NamedOnnxValue.CreateFromTensor("input", new DenseTensor<double>(doubleValues, [doubleValues.Length]));
            }
            else if (inputValues is Onnxify.Data.Numerics.BFloat16[] bfloat16Values)
            {
                var rawInput = bfloat16Values.Select(static value => value.Value).ToArray();
                var pin = System.Runtime.InteropServices.GCHandle.Alloc(rawInput, System.Runtime.InteropServices.GCHandleType.Pinned);
                try
                {
                    using var inputValue = OrtValue.CreateTensorValueWithData(
                        OrtMemoryInfo.DefaultInstance,
                        TensorElementType.BFloat16,
                        [rawInput.Length],
                        pin.AddrOfPinnedObject(),
                        rawInput.Length * sizeof(ushort));
                    using var outputs = session.Run(new RunOptions(), ["input"], [inputValue], ["output"]);
                    return outputs.Single().GetTensorDataAsSpan<bool>().ToArray();
                }
                finally
                {
                    pin.Free();
                }
            }
            else
            {
                throw new ArgumentException($"Unsupported unary test input type '{typeof(TInput)}'.", nameof(inputValues));
            }

            using var results = session.Run([input]);
            return results.Single().AsTensor<bool>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static double[] ExecuteGeneratedDoubleClip(
        CompilerResult<IFile[]> generated,
        double[] inputValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.DoubleClip{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "clip", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<double>().ToArray();
    }

    private static int[] ExecuteGeneratedInt32Clip(
        CompilerResult<IFile[]> generated,
        int[] inputValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int32Clip{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "clip", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<int>().ToArray();
    }

    private static long[] ExecuteGeneratedInt64Clip(
        CompilerResult<IFile[]> generated,
        long[] inputValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int64Clip{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "clip", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<long>().ToArray();
    }

    private static sbyte[] ExecuteGeneratedInt8Clip(
        CompilerResult<IFile[]> generated,
        sbyte[] inputValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int8Clip{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "clip", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int8);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<sbyte>().ToArray();
    }

    private static sbyte[] ExecuteOnnxInt8Clip(OnnxModel model, sbyte[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-int8-clip-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<sbyte>(inputValues, [inputValues.Length])),
            ]);
            return outputs.Single().AsTensor<sbyte>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static long[] ExecuteOnnxInt64Clip(OnnxModel model, long[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-int64-clip-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<long>(inputValues, [inputValues.Length])),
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

    private static int[] ExecuteOnnxInt32Clip(OnnxModel model, int[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-int32-clip-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<int>(inputValues, [inputValues.Length])),
            ]);
            return outputs.Single().AsTensor<int>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static double[] ExecuteOnnxDoubleClip(OnnxModel model, double[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-double-clip-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<double>(inputValues, [inputValues.Length])),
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

    private static IEnumerable<MetadataReference> CompilationReferences()
    {
        var trustedPlatformAssemblies = (string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES");
        if (!string.IsNullOrWhiteSpace(trustedPlatformAssemblies))
        {
            foreach (var path in trustedPlatformAssemblies.Split(Path.PathSeparator))
            {
                yield return MetadataReference.CreateFromFile(path);
            }
        }

        yield return MetadataReference.CreateFromFile(typeof(global::TorchSharp.torch.Tensor).Assembly.Location);
    }

    private static string FormatDiagnostics(IReadOnlyList<CompilerDiagnostic> diagnostics)
    {
        var result = string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => $"{diagnostic.Severity} {diagnostic.Code}: {diagnostic.Message}"));
        return result;
    }

    private static void AssertCloseDouble(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            Assert.InRange(Math.Abs(expected[index] - actual[index]), 0d, 1e-12 * Math.Max(1d, Math.Abs(expected[index])));
        }
    }

    private static void AssertCloseFloat(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            Assert.InRange(MathF.Abs(expected[index] - actual[index]), 0f, 1e-6f * MathF.Max(1f, MathF.Abs(expected[index])));
        }
    }

    private static void AssertSpecialSignFloatResultsEqual(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            if (float.IsNaN(expected[index]))
            {
                Assert.True(float.IsNaN(actual[index]), $"Expected NaN at index {index}, got {actual[index]}.");
                continue;
            }

            Assert.Equal(expected[index], actual[index]);
            if (expected[index] == 0f)
            {
                Assert.Equal(float.IsNegative(expected[index]), float.IsNegative(actual[index]));
            }
        }
    }
}
