using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Onnxify;
using Onnxify.Compiler;

namespace Onnxify.Compiler.Tests;

public sealed class ArithmeticCompilerTests
{
    public static IEnumerable<object[]> PowDtypePairCases =>
        from baseType in new[] { "Int32", "Int64", "Float32", "Float64", "Float16" }
        from exponentType in new[] { "Int32", "Int64", "Float32", "Float64", "Float16" }
        where (baseType == "Float16") == (exponentType == "Float16")
        select new object[] { baseType, exponentType };

    public static IEnumerable<object[]> BinaryArithmeticCases =>
    [
        ["Add", "+", (Func<float, float, float>)((left, right) => left + right)],
        ["Sub", "-", (Func<float, float, float>)((left, right) => left - right)],
        ["Mul", "*", (Func<float, float, float>)((left, right) => left * right)],
        ["Div", "/", (Func<float, float, float>)((left, right) => left / right)],
        ["Pow", "pow", (Func<float, float, float>)MathF.Pow],
        ["Max", "maximum", (Func<float, float, float>)MathF.Max],
        ["Min", "minimum", (Func<float, float, float>)MathF.Min],
    ];

    public static IEnumerable<object[]> UnaryPointwiseCases =>
    [
        ["Abs", "abs", (Func<float, float>)MathF.Abs],
        ["Neg", "neg", (Func<float, float>)(value => -value)],
        ["Exp", "exp", (Func<float, float>)MathF.Exp],
        ["Log", "log", (Func<float, float>)MathF.Log],
        ["Sqrt", "sqrt", (Func<float, float>)MathF.Sqrt],
        ["Floor", "floor", (Func<float, float>)MathF.Floor],
        ["Ceil", "ceil", (Func<float, float>)MathF.Ceiling],
        ["Sin", "sin", (Func<float, float>)MathF.Sin],
        ["Cos", "cos", (Func<float, float>)MathF.Cos],
        ["Tan", "tan", (Func<float, float>)MathF.Tan],
        ["Asin", "asin", (Func<float, float>)MathF.Asin],
        ["Acos", "acos", (Func<float, float>)MathF.Acos],
        ["Atan", "atan", (Func<float, float>)MathF.Atan],
        ["Sinh", "sinh", (Func<float, float>)MathF.Sinh],
        ["Cosh", "cosh", (Func<float, float>)MathF.Cosh],
        ["Asinh", "asinh", (Func<float, float>)MathF.Asinh],
        ["Acosh", "acosh", (Func<float, float>)MathF.Acosh],
        ["Atanh", "atanh", (Func<float, float>)MathF.Atanh],
        ["Erf", "erf", (Func<float, float>)ErrorFunction],
        ["Reciprocal", "reciprocal", (Func<float, float>)(value => 1f / value)],
        ["Round", "round", (Func<float, float>)(value => MathF.Round(value, MidpointRounding.ToEven))],
    ];

    [Theory]
    [MemberData(nameof(BinaryArithmeticCases))]
    public void BinaryArithmeticMappingsAreBidirectionalAndMatchOnnxRuntime(
        string onnxName,
        string csharpOperator,
        Func<float, float, float> expected
    )
    {
        // Torch converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_add, aten_sub, aten_mul, aten_div, aten_pow, aten_maximum, aten_minimum).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Add_Broadcast_MultidirectionalAB, Max_12_Float, Min_12_Float).
        var leftValues = new[] { 2f, 4f, 6f, 8f, 10f, 12f };
        var rightValues = new[] { 2f, 2f, 3f };
        var expectedValues = new float[6];
        for (var row = 0; row < 2; row++)
        {
            for (var column = 0; column < 3; column++)
            {
                expectedValues[row * 3 + column] = expected(leftValues[row * 3 + column], rightValues[column]);
            }
        }

        var onnxModel = CreateBinaryModel(onnxName, [2, 3], [3]);
        var onnxTree = Compiler.CreateTreeFromOnnx(onnxModel);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var onnxOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(onnxTree.Value!.Operations));
        Assert.Equal(CompilerOperationCapability.Bidirectional, onnxOperation.Descriptor.Capability);
        Assert.Equal(onnxName, onnxOperation.Descriptor.Name);
        var generatedCSharp = Compiler.GenerateSourceCode(onnxTree.Value);
        Assert.True(generatedCSharp.IsSuccess, FormatDiagnostics(generatedCSharp.Diagnostics));
        var expectedGeneratedForm = onnxName switch
        {
            "Add" => " + ",
            "Sub" => " - ",
            "Mul" => " * ",
            "Div" => " / ",
            "Pow" => ".pow(",
            "Max" => ".maximum(",
            _ => ".minimum(",
        };
        Assert.Contains(expectedGeneratedForm, generatedCSharp.SourceCode());
        AssertClose(expectedValues, ExecuteGeneratedModule(generatedCSharp, leftValues, rightValues));

        var torchSource = onnxName switch
        {
            "Pow" => "return left.pow(right);",
            "Max" or "Min" => $"return left.{csharpOperator}(right);",
            _ => $"return left {csharpOperator} right;",
        };
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ {torchSource} }}",
            CompilerTestSource.Float32("left"), CompilerTestSource.Float32("right")));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations));
        Assert.Equal(onnxOperation.Descriptor, torchOperation.Descriptor);
        var emitted = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(onnxName, Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        AssertClose(expectedValues, ExecuteOnnx(emitted.Value, leftValues, [2, 3], rightValues, [3]));
    }

    [Fact]
    public void ScalarArithmeticCreatesAnOnnxScalarInitializer()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_add).
        // ONNX runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Add_Broadcast_0x1).
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return input + 2f; }";
        var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(source, CompilerTestSource.Float32("input")));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Single(imported.Value!.Initializers);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal([3f, 4f, 5f], ExecuteOnnxScalar(emitted.Value!, [1f, 2f, 3f]));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal([3f, 4f, 5f], ExecuteGeneratedModule(generated, [1f, 2f, 3f], null, emitted.Value));
    }

    [Fact]
    public void ScalarArithmeticTorchSharpCallCreatesAnOnnxScalarInitializer()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_add).
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Add_Broadcast_0x1).
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return input.add(2f); }";
        var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(source, CompilerTestSource.Float32("input")));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("Add", operation.Descriptor.Name);
        Assert.Single(imported.Value.Initializers);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        AssertClose([3f, 4f, 5f], ExecuteOnnxScalar(emitted.Value!, [1f, 2f, 3f]));
    }

    [Theory]
    [InlineData("torch.xlogy(input, 2f)", false)]
    [InlineData("torch.xlogy(2f, input)", true)]
    public void XLogYTorchSharpScalarOverloadsMatchOnnxRuntimeAndTorchSharp(string expression, bool scalarFirst)
    {
        // TorchLib converter cases: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/special.py::aten_special_xlogy (Tensor, Scalar_Self, Scalar_Other).
        var inputValues = scalarFirst ? new[] { 2f, float.NaN, 4f } : new[] { -2f, 0f, 4f };
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {expression}; }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(source, CompilerTestSource.Float32("input")));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal("XLogY", operation.Descriptor.Name);
        Assert.Single(tree.Value.Initializers);

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(
            ["CastLike", "IsNaN", "Equal", "Log", "Mul", "Where", "Where"],
            emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var expected = scalarFirst
            ? global::TorchSharp.torch.xlogy(2f, input)
            : global::TorchSharp.torch.xlogy(input, 2f);
        var expectedValues = expected.data<float>().ToArray();
        var actualValues = ExecuteOnnxScalar(emitted.Value, inputValues);
        AssertSpecialFloatResultsEqual(expectedValues, actualValues);

        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertSpecialFloatResultsEqual(expectedValues, ExecuteGeneratedModule(generated, inputValues, null, emitted.Value));
    }

    [Theory]
    [InlineData("torch.xlogy(input, scale)")]
    [InlineData("torch.xlogy(scale, input)")]
    public void XLogYDynamicScalarOverloadsAreRejectedWithSourceDiagnostic(string expression)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float scale) {{ return {expression}; }}";

        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Span is not null
            && diagnostic.Message.Contains("tensor operands", StringComparison.Ordinal));
    }

    [Fact]
    public void Relu6LowersToClipAndMatchesTorchSharpAndOnnxRuntime()
    {
        // TorchLib converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py::nn.functional.relu6.
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.nn.functional.relu6(input); }";
        var inputValues = new[] { -2f, -0f, 0.5f, 6f, 9f };
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(source, CompilerTestSource.Float32("input")));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal("Relu6", operation.Descriptor.Name);
        Assert.Empty(tree.Value.Initializers);

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "Relu", "Min"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var expected = global::TorchSharp.torch.nn.functional.relu6(input);
        var expectedValues = expected.data<float>().ToArray();
        Assert.Equal(expectedValues, ExecuteOnnxScalar(emitted.Value, inputValues));

        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expectedValues, ExecuteGeneratedModule(generated, inputValues, null, emitted.Value));
    }

    [Theory]
    [InlineData("return input + 2f;", new float[] { 3f, 4f, 5f })]
    [InlineData("return 2f + input;", new float[] { 3f, 4f, 5f })]
    [InlineData("return torch.add(input, 2f);", new float[] { 3f, 4f, 5f })]
    [InlineData("return torch.add(2f, input);", new float[] { 3f, 4f, 5f })]
    [InlineData("return torch.add(input, 2f, alpha: 1f);", new float[] { 3f, 4f, 5f })]
    [InlineData("return input - 2f;", new float[] { -1f, 0f, 1f })]
    [InlineData("return input * 2f;", new float[] { 2f, 4f, 6f })]
    [InlineData("return input / 2f;", new float[] { 0.5f, 1f, 1.5f })]
    [InlineData("return torch.sub(input, 2f);", new float[] { -1f, 0f, 1f })]
    [InlineData("return torch.sub(2f, input);", new float[] { 1f, 0f, -1f })]
    [InlineData("return torch.sub(input, 2f, alpha: 1f);", new float[] { -1f, 0f, 1f })]
    [InlineData("return torch.mul(input, 2f);", new float[] { 2f, 4f, 6f })]
    [InlineData("return torch.mul(2f, input);", new float[] { 2f, 4f, 6f })]
    [InlineData("return torch.div(input, 2f);", new float[] { 0.5f, 1f, 1.5f })]
    [InlineData("return torch.div(2f, input);", new float[] { 2f, 1f, 2f / 3f })]
    [InlineData("return torch.div(input, 2f, roundingMode: null);", new float[] { 0.5f, 1f, 1.5f })]
    [InlineData("return torch.pow(input, 2f);", new float[] { 1f, 4f, 9f })]
    [InlineData("return input.pow(2f);", new float[] { 1f, 4f, 9f })]
    [InlineData("return torch.pow(2f, input);", new float[] { 2f, 4f, 8f })]
    [InlineData("return 2f - input;", new float[] { 1f, 0f, -1f })]
    [InlineData("return 2f / input;", new float[] { 2f, 1f, 2f / 3f })]
    public void ScalarArithmeticOperandsPreserveOrderAndExecute(string returnStatement, float[] expected)
    {
        // Torch converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_add, aten_sub, aten_mul, aten_div, aten_pow).
        // ONNX Runtime semantics: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Add, Sub, Mul, Div, Pow scalar broadcasting cases).
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ {returnStatement} }}";
        var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(source, CompilerTestSource.Float32("input")));

        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Single(imported.Value!.Initializers);

        var emitted = Compiler.GenerateOnnx(imported.Value);

        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        AssertClose(expected, ExecuteOnnxScalar(emitted.Value!, [1f, 2f, 3f]));

        var generated = Compiler.GenerateSourceCode(imported.Value);

        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertClose(expected, ExecuteGeneratedModule(generated, [1f, 2f, 3f], null, emitted.Value));
    }

    [Theory]
    [InlineData("input + scale")]
    [InlineData("input.add(scale)")]
    [InlineData("torch.add(input, scale)")]
    [InlineData("torch.add(scale, input)")]
    [InlineData("input - scale")]
    [InlineData("scale - input")]
    [InlineData("input * scale")]
    [InlineData("input / scale")]
    [InlineData("scale / input")]
    [InlineData("torch.sub(input, scale)")]
    [InlineData("torch.sub(scale, input)")]
    [InlineData("torch.mul(input, scale)")]
    [InlineData("torch.mul(scale, input)")]
    [InlineData("torch.div(input, scale)")]
    [InlineData("torch.div(scale, input)")]
    public void DynamicScalarArithmeticIsRejectedWithACompilerDiagnostic(string expression)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float scale) {{ return {expression}; }}";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));
        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.NotNull(diagnostic.Span);
    }

    [Theory]
    [InlineData("input.pow(exponent)")]
    [InlineData("torch.pow(scale, input)")]
    public void PowDynamicScalarOverloadsAreRejectedWithSourceDiagnostics(string expression)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float scale, float exponent) {{ return {expression}; }}";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Span is not null
            && diagnostic.Message.Contains("requires tensor inputs", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("torch.add(left, right, alpha: 2f)", "statically known tensor element type")]
    [InlineData("torch.sub(left, right, alpha: 2f)", "statically known tensor element type")]
    [InlineData("torch.add(left, right, alpha: scale)", "compile-time numeric scalar")]
    [InlineData("torch.sub(left, right, alpha: scale)", "compile-time numeric scalar")]
    public void AddAndSubRejectUnsupportedAlphaOverloadsWithSourceDiagnostics(
        string expression,
        string expectedMessage
    )
    {
        // TorchLib overloads: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_add and ::aten_sub.
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right, float scale) {{ return {expression}; }}";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains(expectedMessage, diagnostic.Message, StringComparison.Ordinal);
        Assert.NotNull(diagnostic.Span);
    }

    [Theory]
    [InlineData("torch.add(left, right, alpha: 2f)", "Add", new float[] { 7f, 1f, 6f })]
    [InlineData("torch.sub(left, right, alpha: 2f)", "Sub", new float[] { -1f, -11f, 10f })]
    public void AddAndSubNonDefaultAlphaLowerWithKnownTensorDtypes(
        string expression,
        string expectedOperator,
        float[] expectedValues)
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_add/aten_sub.
        var leftValues = new[] { 3f, -5f, 8f };
        var rightValues = new[] { 2f, 3f, -1f };
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return {expression}; }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            source,
            CompilerTestSource.Float32("left"),
            CompilerTestSource.Float32("right")));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal(["Mul", expectedOperator], tree.Value!.Operations
            .OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Descriptor.Name));
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Mul", expectedOperator], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        AssertClose(expectedValues, ExecuteOnnx(emitted.Value, leftValues, [3], rightValues, [3]));

        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertClose(expectedValues, ExecuteGeneratedModule(generated, leftValues, rightValues, emitted.Value));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var scaledRight = eagerRight * 2f;
        using var eagerOutput = expectedOperator == "Add" ? eagerLeft + scaledRight : eagerLeft - scaledRight;
        AssertClose(expectedValues, eagerOutput.data<float>().ToArray());
    }

    [Theory]
    [InlineData("floor", false)]
    [InlineData("floor", true)]
    [InlineData("trunc", false)]
    [InlineData("trunc", true)]
    public void FloatingDivModesMatchOnnxAndGeneratedTorchSharp(string mode, bool tensorDivisor)
    {
        var leftValues = new[] { -7.5f, 7.5f, -5.5f, 5.5f, float.NegativeInfinity, float.PositiveInfinity, float.NaN };
        var rightValues = Enumerable.Repeat(3f, leftValues.Length).ToArray();
        var expected = leftValues.Select(value =>
        {
            var quotient = value / 3f;
            return mode == "floor" ? MathF.Floor(quotient) : MathF.Truncate(quotient);
        }).ToArray();
        var dividendName = tensorDivisor ? "left" : "input";
        var expression = tensorDivisor
            ? $"torch.div(left, right, roundingMode: \"{mode}\")"
            : $"torch.div({dividendName}, 3f, roundingMode: \"{mode}\")";
        var parameters = tensorDivisor
            ? "global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right"
            : "global::TorchSharp.torch.Tensor input";
        var source = $"public global::TorchSharp.torch.Tensor forward({parameters}) {{ return {expression}; }}";
        (string Name, CompilerElementType ElementType)[] inputDescriptors = tensorDivisor
            ? new[] { CompilerTestSource.Float32("left"), CompilerTestSource.Float32("right") }
            : [CompilerTestSource.Float32("input")];
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(source, inputDescriptors));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var expectedOperations = new[] { "Div", mode == "floor" ? "Floor" : "Trunc" };
        Assert.Equal(expectedOperations, tree.Value!.Operations.OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Descriptor.Name));
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var expectedNodes = mode == "floor"
            ? new[] { "Div", "Floor" }
            : ["Div", "Abs", "Floor", "Sign", "Mul"];
        Assert.Equal(expectedNodes, emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        var actual = tensorDivisor
            ? ExecuteOnnx(emitted.Value, leftValues, [leftValues.Length], rightValues, [rightValues.Length])
            : ExecuteOnnxScalar(emitted.Value, leftValues);
        AssertClose(expected, actual);

        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var generatedValues = tensorDivisor
            ? ExecuteGeneratedBroadcastModule(generated, leftValues, [leftValues.Length], rightValues, [rightValues.Length])
            : ExecuteGeneratedModule(generated, leftValues, null, emitted.Value);
        AssertClose(expected, generatedValues);
    }

    [Theory]
    [InlineData("null", false)]
    [InlineData("null", true)]
    [InlineData("floor", false)]
    [InlineData("floor", true)]
    [InlineData("trunc", false)]
    [InlineData("trunc", true)]
    public void IntegerDivModesPreservePromotionAndScalarSemantics(string mode, bool tensorDivisor)
    {
        var leftValues = new[] { -7, 7, -5, 5 };
        var rightValues = new[] { 2, -2, 2, -2 };
        var outputType = mode == "null" ? CompilerElementType.Float32 : CompilerElementType.Int32;
        var expected = new float[leftValues.Length];
        for (var index = 0; index < expected.Length; index++)
        {
            var divisor = tensorDivisor ? rightValues[index] : 2.5f;
            var quotient = leftValues[index] / (float)divisor;
            var value = mode switch
            {
                "floor" => MathF.Floor(quotient),
                "trunc" => MathF.Truncate(quotient),
                _ => quotient,
            };
            expected[index] = outputType == CompilerElementType.Int32 ? (int)value : value;
        }

        var roundingArgument = mode == "null" ? "null" : $"\"{mode}\"";
        var dividendName = tensorDivisor ? "left" : "input";
        var expression = tensorDivisor
            ? $"torch.div(left, right, roundingMode: {roundingArgument})"
            : $"torch.div({dividendName}, 2.5f, roundingMode: {roundingArgument})";
        var parameters = tensorDivisor
            ? "global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right"
            : "global::TorchSharp.torch.Tensor input";
        var source = $"public global::TorchSharp.torch.Tensor forward({parameters}) {{ return {expression}; }}";
        (string Name, CompilerElementType ElementType)[] inputs = tensorDivisor
            ? new[] { ("left", CompilerElementType.Int32), ("right", CompilerElementType.Int32) }
            : [("input", CompilerElementType.Int32)];
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputsAndOutputs(
            source,
            inputs,
            [("output", outputType)]));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal(outputType,
            Assert.IsType<CompilerTensorType>(tree.Value!.Outputs.Single().Type).ElementType);
        var operationNames = tree.Value.Operations.OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Descriptor.Name).ToArray();
        Assert.Contains("Div", operationNames);
        if (mode is "floor" or "trunc")
        {
            Assert.Contains(mode == "floor" ? "Floor" : "Trunc", operationNames);
            Assert.Equal("Cast", operationNames[^1]);
        }

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        (string Name, int[] Values)[] namedInputs = tensorDivisor
            ? new (string Name, int[] Values)[] { ("left", leftValues), ("right", rightValues) }
            : [("input", leftValues)];
        var onnxValues = outputType == CompilerElementType.Float32
            ? ExecuteOnnxTyped<int, float>(emitted.Value!, namedInputs)
            : ExecuteOnnxTyped<int, int>(emitted.Value!, namedInputs).Select(static value => (float)value).ToArray();
        AssertClose(expected, onnxValues);
        var generatedValues = outputType == CompilerElementType.Float32
            ? ExecuteGeneratedTyped<int, float>(
                generated, global::TorchSharp.torch.ScalarType.Int32, namedInputs, emitted.Value)
            : ExecuteGeneratedTyped<int, int>(
                generated, global::TorchSharp.torch.ScalarType.Int32, namedInputs, emitted.Value)
                .Select(static value => (float)value).ToArray();
        AssertClose(expected, generatedValues);
    }

    [Theory]
    [InlineData(CompilerElementType.Int32)]
    [InlineData(CompilerElementType.Int64)]
    public void PowIntegerTensorWithFloatingScalarExponentProducesFloat32(CompilerElementType inputElementType)
    {
        var source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return input.pow(1.5f); }";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputsAndOutputs(
            source,
            [("input", inputElementType)],
            [("output", CompilerElementType.Float32)]));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal(CompilerElementType.Float32,
            Assert.IsType<CompilerTensorType>(tree.Value!.Outputs.Single().Type).ElementType);
        Assert.Equal(["Cast", "Pow"], tree.Value.Operations.OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Descriptor.Name));
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Cast", "Pow"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));

        var expected = new[] { MathF.Pow(2f, 1.5f), MathF.Pow(3f, 1.5f), MathF.Pow(4f, 1.5f) };
        if (inputElementType == CompilerElementType.Int32)
        {
            var values = new[] { 2, 3, 4 };
            AssertClose(expected, ExecuteOnnxTyped<int, float>(emitted.Value, [("input", values)]));
            AssertClose(expected, ExecuteGeneratedTyped<int, float>(generated, global::TorchSharp.torch.ScalarType.Int32, [("input", values)], emitted.Value));
        }
        else
        {
            var values = new long[] { 2, 3, 4 };
            AssertClose(expected, ExecuteOnnxTyped<long, float>(emitted.Value, [("input", values)]));
            AssertClose(expected, ExecuteGeneratedTyped<long, float>(generated, global::TorchSharp.torch.ScalarType.Int64, [("input", values)], emitted.Value));
        }
    }


    [Fact]
    public void KnownIncompatibleBroadcastShapesProduceAnExplicitDiagnostic()
    {
        // Runtime validation case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Add_Invalid_Broadcast).
        var model = CreateBinaryModel("Add", [2, 3], [4]);
        var result = Compiler.CreateTreeFromOnnx(model);
        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains("cannot be broadcast", diagnostic.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void BinaryMappingsSupportMultidirectionalBroadcastingAcrossSeveralRanks()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (TorchLibOpInfo("add", core_ops.aten_add)).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Add_Broadcast_2x1x4_1x3x1 and MathOpTest.Add_Invalid_Broadcast).
        var leftShape = new long[] { 2, 1, 4 };
        var rightShape = new long[] { 1, 3, 1 };
        var outputShape = new long[] { 2, 3, 4 };
        var leftValues = new[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f };
        var rightValues = new[] { 10f, 20f, 30f };
        var expected = new float[24];
        for (var batch = 0; batch < 2; batch++)
        {
            for (var row = 0; row < 3; row++)
            {
                for (var column = 0; column < 4; column++)
                {
                    expected[(batch * 3 + row) * 4 + column] = leftValues[batch * 4 + column] + rightValues[row];
                }
            }
        }

        var onnxModel = CreateBinaryModel("Add", leftShape, rightShape, outputShape);
        var onnxTree = Compiler.CreateTreeFromOnnx(onnxModel);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var generated = Compiler.GenerateSourceCode(onnxTree.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedBroadcastModule(generated, leftValues, leftShape, rightValues, rightShape));
        Assert.Equal(expected, ExecuteOnnx(onnxModel, leftValues, leftShape, rightValues, rightShape));

        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) { return left + right; }";
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            source, CompilerTestSource.Float32("left"), CompilerTestSource.Float32("right")));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        Assert.Equal(
            Assert.IsType<CompilerOnnxStep>(onnxTree.Value!.Operations.Single()).Descriptor,
            Assert.IsType<CompilerOnnxStep>(torchTree.Value!.Operations.Single()).Descriptor);
        var emitted = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteOnnx(emitted.Value!, leftValues, leftShape, rightValues, rightShape));
    }

    [Fact]
    public void AddInt32ImportAndExportPreserveDtypeAcrossBroadcasting()
    {
        // ONNX Runtime CPU kernel: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (Add, opset 14, int32_t).
        // TorchLib candidate: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_add.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2, 2]));
        model.Graph.AddNode(new Onnxify.Add("add", new Onnxify.AddInputOutputOptions
        {
            A = left, B = right, C = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Add", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { -3, 4 };
        var rightValues = new[] { 10, -2 };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerOutput = eagerLeft + eagerRight;
        var expected = eagerOutput.data<int>().ToArray();
        Assert.Equal([7, -5, 14, 2], expected);
        Assert.Equal(expected, ExecuteGeneratedInt32BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt32Broadcast(emitted.Value!, leftValues, rightValues));

        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) { return left + right; }";
        var scanned = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));
        Assert.True(scanned.IsSuccess, FormatDiagnostics(scanned.Diagnostics));
        Assert.Equal("Add", Assert.IsType<CompilerOnnxStep>(Assert.Single(scanned.Value!.Operations)).Descriptor.Name);
        var scannedOnnx = Compiler.GenerateOnnx(scanned.Value);
        Assert.True(scannedOnnx.IsSuccess, FormatDiagnostics(scannedOnnx.Diagnostics));
        Assert.IsType<Onnxify.Add>(Assert.Single(scannedOnnx.Value!.Graph.Nodes));
    }

    [Fact]
    public void AddInt64ImportAndExportPreserveDtypeAcrossBroadcasting()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<long>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<long>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<long>([2, 2]));
        model.Graph.AddNode(new Onnxify.Add("add", new Onnxify.AddInputOutputOptions { A = left, B = right, C = output }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var leftValues = new long[] { -3, 4 };
        var rightValues = new long[] { 10, -2 };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerOutput = eagerLeft + eagerRight;
        var expected = eagerOutput.data<long>().ToArray();

        Assert.Equal(expected, ExecuteGeneratedInt64BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt64Broadcast(emitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void AddFloat16ImportAndExportPreserveDtypeAcrossBroadcasting()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<Half>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<Half>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([2, 2]));
        model.Graph.AddNode(new Onnxify.Add("add", new Onnxify.AddInputOutputOptions { A = left, B = right, C = output }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var leftValues = new[] { 1.25f, -2.5f };
        var rightValues = new[] { 3.5f, -4.25f };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = eagerLeft + eagerRight;
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();

        Assert.Equal(expected, ExecuteGeneratedHalfBroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxHalfBroadcast(emitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void AddInt8AndInt16ImportAndExportPreserveDtypeAcrossBroadcasting()
    {
        AssertIntegerPointwiseType("Add",
            new sbyte[] { -3, 4 }, new sbyte[] { 10, -2 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
            static tensor => tensor.data<sbyte>().ToArray());
        AssertIntegerPointwiseType("Add",
            new short[] { -300, 400 }, new short[] { 1000, -200 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int16),
            static tensor => tensor.data<short>().ToArray());
    }

    [Fact]
    public void AddCmulInt8AndInt16ImportAndExportPreserveDtype()
    {
        AssertAddCmulIntegerType(
            new sbyte[] { 1, -2 }, new sbyte[] { 2, 3 }, new sbyte[] { 3, 2 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
            static tensor => tensor.data<sbyte>().ToArray());
        AssertAddCmulIntegerType(
            new short[] { 100, -200 }, new short[] { 20, 30 }, new short[] { 30, 20 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int16),
            static tensor => tensor.data<short>().ToArray());
    }

    [Theory]
    [InlineData("Sub")]
    [InlineData("Mul")]
    public void SubAndMulInt8AndInt16ImportAndExportPreserveDtypeAcrossBroadcasting(string opType)
    {
        AssertIntegerPointwiseType(opType,
            new sbyte[] { 12, 20 }, new sbyte[] { 3, 4 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
            static tensor => tensor.data<sbyte>().ToArray());
        AssertIntegerPointwiseType(opType,
            new short[] { 1200, 2000 }, new short[] { 300, 400 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int16),
            static tensor => tensor.data<short>().ToArray());
    }

    [Theory]
    [InlineData("Max")]
    [InlineData("Min")]
    public void MaxAndMinInt8ImportAndExportPreserveDtypeAcrossBroadcasting(string opType)
    {
        AssertIntegerPointwiseType(opType,
            new sbyte[] { -12, 20 }, new sbyte[] { 3, -4 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
            static tensor => tensor.data<sbyte>().ToArray());
    }

    [Theory]
    [InlineData("Boolean")]
    [InlineData("Complex64")]
    [InlineData("Complex128")]
    [InlineData("UInt16")]
    [InlineData("UInt32")]
    [InlineData("UInt64")]
    public void AddRejectsCpuUnsupportedElementTypes(string elementType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var type = elementType switch
        {
            "Boolean" => OnnxTensorType.Create<bool>([2]),
            "Complex64" => OnnxTensorType.Create<Onnxify.Abstractions.Data.Numerics.Complex64>([2]),
            "Complex128" => OnnxTensorType.Create<Onnxify.Abstractions.Data.Numerics.Complex128>([2]),
            "UInt16" => OnnxTensorType.Create<ushort>([2]),
            "UInt32" => OnnxTensorType.Create<uint>([2]),
            _ => OnnxTensorType.Create<ulong>([2]),
        };
        var left = model.Graph.AddInput("left", type);
        var right = model.Graph.AddInput("right", type);
        var output = model.Graph.AddOutput("output", type);
        model.Graph.AddNode(new Onnxify.Add("add", new Onnxify.AddInputOutputOptions
        {
            A = left, B = right, C = output,
        }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains(elementType, diagnostic.Message, StringComparison.Ordinal);
        Assert.Contains("ONNX Runtime CPU", diagnostic.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("Pow")]
    [InlineData("Sub")]
    [InlineData("Mul")]
    [InlineData("Max")]
    [InlineData("Min")]
    public void IntegerBinaryPointwiseMappingsImportAndExportPreserveDtypeAcrossBroadcasting(string opType)
    {
        // ONNX Runtime CPU opset-14 int32_t registrations: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc.
        // TorchLib candidates: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_pow, ::aten_sub, ::aten_mul, ::aten_maximum, and ::aten_minimum.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2, 2]));
        OnnxNode node = opType switch
        {
            "Pow" => new Onnxify.Pow("arithmetic", new Onnxify.PowInputOutputOptions { X = left, Y = right, Z = output }),
            "Sub" => new Onnxify.Sub("arithmetic", new Onnxify.SubInputOutputOptions { A = left, B = right, C = output }),
            "Mul" => new Onnxify.Mul("arithmetic", new Onnxify.MulInputOutputOptions { A = left, B = right, C = output }),
            "Max" => new Onnxify.Max("arithmetic", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output }),
            _ => new Onnxify.Min("arithmetic", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output }),
        };
        model.Graph.AddNode(node);

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(opType, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { 12, 20 };
        var rightValues = new[] { 3, 4 };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerOutput = opType switch
        {
            "Pow" => eagerLeft.pow(eagerRight),
            "Sub" => eagerLeft - eagerRight,
            "Mul" => eagerLeft * eagerRight,
            "Max" => eagerLeft.maximum(eagerRight),
            _ => eagerLeft.minimum(eagerRight),
        };
        var expected = eagerOutput.data<int>().ToArray();
        var explicitExpected = opType switch
        {
            "Pow" => new[] { 1728, 20736, 8000, 160000 },
            "Sub" => new[] { 9, 8, 17, 16 },
            "Mul" => new[] { 36, 48, 60, 80 },
            "Max" => new[] { 12, 12, 20, 20 },
            _ => new[] { 3, 4, 3, 4 },
        };
        Assert.Equal(explicitExpected, expected);
        Assert.Equal(expected, ExecuteGeneratedInt32BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt32Broadcast(emitted.Value!, leftValues, rightValues));
    }

    [Theory]
    [InlineData("Add")]
    [InlineData("Mul")]
    [InlineData("Max")]
    [InlineData("Min")]
    public void UInt8PointwiseArithmeticImportAndExportPreserveDtypeAcrossBroadcasting(string opType)
    {
        // ONNX Runtime CPU opset-14 uint8_t kernels and ONNXScript tensor_typing.py TTensor intersection.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<byte>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<byte>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<byte>([2, 2]));
        OnnxNode node = opType switch
        {
            "Add" => new Onnxify.Add("arithmetic", new Onnxify.AddInputOutputOptions { A = left, B = right, C = output }),
            "Mul" => new Onnxify.Mul("arithmetic", new Onnxify.MulInputOutputOptions { A = left, B = right, C = output }),
            "Max" => new Onnxify.Max("arithmetic", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output }),
            _ => new Onnxify.Min("arithmetic", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output }),
        };
        model.Graph.AddNode(node);

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new byte[] { 5, 10 };
        var rightValues = new byte[] { 3, 4 };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var eagerOutput = opType == "Add"
            ? eagerLeft + eagerRight
            : opType switch
            {
                "Mul" => eagerLeft * eagerRight,
                "Max" => eagerLeft.maximum(eagerRight),
                _ => eagerLeft.minimum(eagerRight),
            };
        var expected = eagerOutput.data<byte>().ToArray();
        var explicitExpected = opType switch
        {
            "Add" => new byte[] { 8, 9, 13, 14 },
            "Mul" => new byte[] { 15, 20, 30, 40 },
            "Max" => new byte[] { 5, 5, 10, 10 },
            _ => new byte[] { 3, 4, 3, 4 },
        };
        Assert.Equal(explicitExpected, expected);
        Assert.Equal(expected, ExecuteGeneratedUInt8BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxUInt8Broadcast(emitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void PowFloatBaseAndInt32ExponentPreserveTorchLibTypePromotion()
    {
        // TorchLib aten_pow has an explicit type-promotion TODO; ONNX Runtime case: Pow_float_int32.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<float>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([2, 2]));
        model.Graph.AddNode(new Onnxify.Pow("pow", new Onnxify.PowInputOutputOptions
        {
            X = left, Y = right, Z = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Pow", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { 2f, 3f };
        var rightValues = new[] { 2, 3 };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerOutput = eagerLeft.pow(eagerRight);
        var expected = eagerOutput.data<float>().ToArray();
        Assert.Equal([4f, 8f, 9f, 27f], expected);
        Assert.Equal(expected, ExecuteGeneratedFloatInt32BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxFloatInt32Broadcast(emitted.Value!, leftValues, rightValues));
    }

    [Theory]
    [InlineData("Boolean")]
    [InlineData("UInt32")]
    [InlineData("Complex64")]
    public void PowRejectsTypesOutsideTorchLibOnnxRuntimeCpuIntersection(string unsupportedType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var supportedInput = model.Graph.AddInput("supported", OnnxTensorType.Create<float>([2]));
        var unsupportedTensorType = unsupportedType switch
        {
            "Boolean" => OnnxTensorType.Create<bool>([2]),
            "UInt32" => OnnxTensorType.Create<uint>([2]),
            _ => OnnxTensorType.Create<Onnxify.Abstractions.Data.Numerics.Complex64>([2]),
        };
        var unsupportedInput = model.Graph.AddInput("unsupported", unsupportedTensorType);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([2]));
        model.Graph.AddNode(new Onnxify.Pow("pow", new Onnxify.PowInputOutputOptions
        {
            X = supportedInput, Y = unsupportedInput, Z = output,
        }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains(unsupportedType, diagnostic.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void PowRejectsMixedFloat16InputsOnCpu()
    {
        // ONNX Runtime CPU runs Float16×Float16 Pow, while Pow_float_float16 is gated to CUDA/CoreML in element_wise_ops_test.cc.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var halfBase = model.Graph.AddInput("half_base", OnnxTensorType.Create<Half>([2]));
        var floatExponent = model.Graph.AddInput("float_exponent", OnnxTensorType.Create<float>([2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([2]));
        model.Graph.AddNode(new Onnxify.Pow("pow", new Onnxify.PowInputOutputOptions
        {
            X = halfBase, Y = floatExponent, Z = output,
        }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains("both inputs are Float16", diagnostic.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void PowRejectsOutputTypeDifferentFromBase()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(2) };
        var baseInput = model.Graph.AddInput("base", OnnxTensorType.Create<float>(shape));
        var exponentInput = model.Graph.AddInput("exponent", OnnxTensorType.Create<int>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        model.Graph.AddNode(new Onnxify.Pow("pow", new Onnxify.PowInputOutputOptions
        {
            X = baseInput,
            Y = exponentInput,
            Z = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type must match its input", StringComparison.Ordinal));
    }

    [Theory]
    [MemberData(nameof(PowDtypePairCases))]
    public void PowSupportedDtypePairsMatchOnnxRuntimeAndTorchSharp(string baseType, string exponentType)
    {
        // ONNX Runtime CPU registrations: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (EnabledPow12BaseTypes and EnabledPow12ExpTypes).
        var model = CreatePowDtypeRoundTripModel(baseType, exponentType);
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { 2f, 3f };
        var rightValues = new[] { 2f, 2f };
        using var leftInput = global::TorchSharp.torch.tensor(leftValues, [leftValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var rightInput = global::TorchSharp.torch.tensor(rightValues, [rightValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var left = leftInput.to_type(Enum.Parse<global::TorchSharp.torch.ScalarType>(baseType));
        using var right = rightInput.to_type(Enum.Parse<global::TorchSharp.torch.ScalarType>(exponentType));
        using var eagerPow = left.pow(right);
        using var eager = eagerPow.to_type(global::TorchSharp.torch.ScalarType.Float32);
        var expected = eager.data<float>().ToArray();
        Assert.Equal([4f, 9f], expected);
        Assert.Equal(expected, ExecuteOnnxFloatPow(emitted.Value!, leftValues, rightValues));
        Assert.Equal(expected, ExecuteGeneratedFloatPow(generated, leftValues, rightValues));
    }

    private static OnnxModel CreatePowDtypeRoundTripModel(string baseType, string exponentType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(2) };
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<float>(shape));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<float>(shape));

        var leftTyped = CastInput(left, "left_typed", baseType);
        var rightTyped = CastInput(right, "right_typed", exponentType);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(shape));
        OnnxValue powOutput = baseType == "Float32"
            ? output
            : model.Graph.AddValue("pow_typed", new OnnxTensorType(ClrTypeForPow(baseType), OnnxTensorShape.Create(shape), string.Empty));
        model.Graph.AddNode(new Onnxify.Pow("pow", new Onnxify.PowInputOutputOptions
        {
            X = new OnnxEdge(leftTyped.Name),
            Y = new OnnxEdge(rightTyped.Name),
            Z = powOutput,
        }));
        if (baseType != "Float32")
        {
            model.Graph.AddNode(new Onnxify.Cast("cast_pow_output", new Onnxify.CastInputOutputOptions
            {
                Input = new OnnxEdge(powOutput.Name),
                To = 1,
                Output = new OnnxEdge(output.Name),
            }));
        }

        return model;

        OnnxValue CastInput(OnnxValue input, string name, string targetType)
        {
            if (targetType == "Float32")
            {
                return input;
            }

            var code = OnnxCodeForPow(targetType);
            var castOutput = model.Graph.AddValue(name, new OnnxTensorType(ClrTypeForPow(targetType), OnnxTensorShape.Create(shape), string.Empty));
            model.Graph.AddNode(new Onnxify.Cast($"cast_{name}", new Onnxify.CastInputOutputOptions
            {
                Input = new OnnxEdge(input.Name),
                To = code,
                Output = new OnnxEdge(castOutput.Name),
            }));
            return castOutput;
        }
    }

    private static long OnnxCodeForPow(string typeName)
    {
        return typeName switch
        {
            "Int32" => 6,
            "Int64" => 7,
            "Float32" => 1,
            "Float64" => 11,
            "Float16" => 10,
            _ => throw new ArgumentOutOfRangeException(nameof(typeName), typeName, "Unknown Pow dtype."),
        };
    }

    private static Type ClrTypeForPow(string typeName)
    {
        return typeName switch
        {
            "Int32" => typeof(int),
            "Int64" => typeof(long),
            "Float32" => typeof(float),
            "Float64" => typeof(double),
            "Float16" => typeof(Half),
            _ => throw new ArgumentOutOfRangeException(nameof(typeName), typeName, "Unknown Pow dtype."),
        };
    }

    private static float[] ExecuteOnnxFloatPow(OnnxModel model, float[] leftValues, float[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-pow-dtype-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<float>(leftValues, [leftValues.Length])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<float>(rightValues, [rightValues.Length])),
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

    private static float[] ExecuteGeneratedFloatPow(CompilerResult<IFile[]> generated, float[] leftValues, float[] rightValues)
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.PowDtype{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "pow");
        using var left = global::TorchSharp.torch.tensor(leftValues, [leftValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [rightValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<float>().ToArray();
    }

    [Theory]
    [InlineData("Sub")]
    [InlineData("Mul")]
    [InlineData("Div")]
    [InlineData("Pow")]
    [InlineData("Max")]
    [InlineData("Min")]
    public void BinaryFloat16ImportAndExportPreserveDtypeAcrossBroadcasting(string opType)
    {
        // ONNX Runtime CPU: Div TestBinaryFloat16, Pow Float16 TestBinaryFloat16, Max_12_MLFloat16, and Min_12_MLFloat16.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<Half>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<Half>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([2, 2]));
        OnnxNode node = opType switch
        {
            "Sub" => new Onnxify.Sub("subtract", new Onnxify.SubInputOutputOptions { A = left, B = right, C = output }),
            "Mul" => new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions { A = left, B = right, C = output }),
            "Div" => new Onnxify.Div("divide", new Onnxify.DivInputOutputOptions { A = left, B = right, C = output }),
            "Pow" => new Onnxify.Pow("power", new Onnxify.PowInputOutputOptions { X = left, Y = right, Z = output }),
            "Max" => new Onnxify.Max("maximum", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output }),
            _ => new Onnxify.Min("minimum", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output }),
        };
        model.Graph.AddNode(node);

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { 1f, 3f };
        var rightValues = opType == "Div" ? new[] { 2f, 1.5f } : new[] { 2f, 0f };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = opType switch
        {
            "Sub" => eagerLeft - eagerRight,
            "Mul" => eagerLeft * eagerRight,
            "Div" => eagerLeft.div(eagerRight),
            "Pow" => eagerLeft.pow(eagerRight),
            "Max" => eagerLeft.maximum(eagerRight),
            _ => eagerLeft.minimum(eagerRight),
        };
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        var explicitExpected = opType switch
        {
            "Sub" => new[] { -1f, 1f, 1f, 3f },
            "Mul" => new[] { 2f, 0f, 6f, 0f },
            "Div" => new[] { 0.5f, 0.66650390625f, 1.5f, 2f },
            "Pow" => new[] { 1f, 1f, 9f, 1f },
            "Max" => new[] { 2f, 1f, 3f, 3f },
            _ => new[] { 1f, 0f, 2f, 0f },
        };
        Assert.Equal(explicitExpected, expected);
        Assert.Equal(expected, ExecuteGeneratedHalfBroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxHalfBroadcast(emitted.Value!, leftValues, rightValues));
    }

    [Theory]
    [InlineData("Max", "Boolean")]
    [InlineData("Min", "Complex64")]
    [InlineData("Max", "Int16")]
    [InlineData("Min", "UInt32")]
    public void MaxMinRejectTypesOutsideTorchLibOnnxRuntimeCpuIntersection(string opType, string elementType)
    {
        // TorchLib candidates: aten_maximum/aten_minimum in core.py; CPU types are limited by element_wise_ops.cc's Max/Min type-control lists.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var type = elementType switch
        {
            "Boolean" => OnnxTensorType.Create<bool>([2]),
            "Complex64" => OnnxTensorType.Create<Onnxify.Abstractions.Data.Numerics.Complex64>([2]),
            "Int16" => OnnxTensorType.Create<short>([2]),
            _ => OnnxTensorType.Create<uint>([2]),
        };
        var left = model.Graph.AddInput("left", type);
        var right = model.Graph.AddInput("right", type);
        var output = model.Graph.AddOutput("output", type);
        OnnxNode node = opType == "Max"
            ? new Onnxify.Max("maximum", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output })
            : new Onnxify.Min("minimum", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output });
        model.Graph.AddNode(node);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains(elementType, diagnostic.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("Max")]
    [InlineData("Min")]
    public void MaxMinRejectMismatchedKnownInputTypes(string opType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<float>([2]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([2]));
        OnnxNode node = opType == "Max"
            ? new Onnxify.Max("maximum", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output })
            : new Onnxify.Min("minimum", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output });
        model.Graph.AddNode(node);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains("requires matching input element types", diagnostic.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("Sub", "Complex64")]
    [InlineData("Sub", "UInt8")]
    [InlineData("Mul", "Boolean")]
    public void SubAndMulRejectUnsupportedTorchLibDtypes(string opType, string elementType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var type = elementType switch
        {
            "Boolean" => OnnxTensorType.Create<bool>([2]),
            "UInt8" => OnnxTensorType.Create<byte>([2]),
            _ => OnnxTensorType.Create<Onnxify.Abstractions.Data.Numerics.Complex64>([2]),
        };
        var left = model.Graph.AddInput("left", type);
        var right = model.Graph.AddInput("right", type);
        var output = model.Graph.AddOutput("output", type);
        OnnxNode node = opType == "Sub"
            ? new Onnxify.Sub("arithmetic", new Onnxify.SubInputOutputOptions { A = left, B = right, C = output })
            : new Onnxify.Mul("arithmetic", new Onnxify.MulInputOutputOptions { A = left, B = right, C = output });
        model.Graph.AddNode(node);

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains(elementType, diagnostic.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AddRejectsMismatchedKnownInputElementTypes()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<float>([2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([2]));
        model.Graph.AddNode(new Onnxify.Add("add", new Onnxify.AddInputOutputOptions
        {
            A = left, B = right, C = output,
        }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains("matching input element types", diagnostic.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void DivRejectsIntegerTypesWhoseOnnxSemanticsDifferFromTorchSharp()
    {
        // TorchLib aten_div is restricted to TFloat and notes that PyTorch integer inputs are promoted to float.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2]));
        model.Graph.AddNode(new Onnxify.Div("div", new Onnxify.DivInputOutputOptions
        {
            A = left, B = right, C = output,
        }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics, static item => item.Severity == CompilerDiagnosticSeverity.Error);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Contains("promotion semantics", diagnostic.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void PointwiseAdditionPreservesFloat64DtypeFromOnnxThroughGeneratedTorchSharp()
    {
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Add_double).
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (TorchLibOpInfo("add", core_ops.aten_add));
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<double>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<double>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([2, 2]));
        model.Graph.AddNode(new Onnxify.Add(
            "add",
            new Onnxify.AddInputOutputOptions
            {
                A = left,
                B = right,
                C = output,
            }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));

        var leftValues = new[] { 1d, 2d };
        var rightValues = new[] { 10d, 20d };
        var expected = new[] { 11d, 21d, 12d, 22d };
        Assert.Equal(expected, ExecuteGeneratedDoubleBroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxDouble(model, leftValues, rightValues));

        var emitted = Compiler.GenerateOnnx(imported.Value!);

        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.IsType<Onnxify.Add>(Assert.Single(emitted.Value!.Graph.Nodes));
        Assert.Equal(expected, ExecuteOnnxDouble(emitted.Value, leftValues, rightValues));
    }

    [Theory]
    [InlineData("Div")]
    [InlineData("Sub")]
    [InlineData("Mul")]
    [InlineData("Pow")]
    [InlineData("Max")]
    [InlineData("Min")]
    public void BinaryPointwiseFloat64MappingsMatchGeneratedTorchSharpAndOnnxRuntime(string opType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<double>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<double>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([2, 2]));
        OnnxNode node = opType switch
        {
            "Div" => new Onnxify.Div("binary", new Onnxify.DivInputOutputOptions { A = left, B = right, C = output }),
            "Sub" => new Onnxify.Sub("binary", new Onnxify.SubInputOutputOptions { A = left, B = right, C = output }),
            "Mul" => new Onnxify.Mul("binary", new Onnxify.MulInputOutputOptions { A = left, B = right, C = output }),
            "Pow" => new Onnxify.Pow("binary", new Onnxify.PowInputOutputOptions { X = left, Y = right, Z = output }),
            "Max" => new Onnxify.Max("binary", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output }),
            _ => new Onnxify.Min("binary", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output }),
        };
        model.Graph.AddNode(node);

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { 2d, 3d };
        var rightValues = new[] { 3d, 1.5d };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = opType switch
        {
            "Div" => eagerLeft / eagerRight,
            "Sub" => eagerLeft - eagerRight,
            "Mul" => eagerLeft * eagerRight,
            "Pow" => eagerLeft.pow(eagerRight),
            "Max" => eagerLeft.maximum(eagerRight),
            _ => eagerLeft.minimum(eagerRight),
        };
        var expected = eagerOutput.data<double>().ToArray();
        var generatedValues = ExecuteGeneratedDoubleBroadcastModule(generated, leftValues, rightValues);
        var runtimeValues = ExecuteOnnxDoubleBroadcast(emitted.Value!, leftValues, rightValues);
        Assert.Equal(expected.Length, generatedValues.Length);
        Assert.Equal(expected.Length, runtimeValues.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            Assert.Equal(expected[index], generatedValues[index], 12);
            Assert.Equal(expected[index], runtimeValues[index], 12);
        }
    }

    [Theory]
    [InlineData("Sub")]
    [InlineData("Mul")]
    [InlineData("Pow")]
    [InlineData("Max")]
    [InlineData("Min")]
    public void BinaryPointwiseInt64MappingsMatchGeneratedTorchSharpAndOnnxRuntime(string opType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<long>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<long>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<long>([2, 2]));
        OnnxNode node = opType switch
        {
            "Sub" => new Onnxify.Sub("binary", new Onnxify.SubInputOutputOptions { A = left, B = right, C = output }),
            "Mul" => new Onnxify.Mul("binary", new Onnxify.MulInputOutputOptions { A = left, B = right, C = output }),
            "Pow" => new Onnxify.Pow("binary", new Onnxify.PowInputOutputOptions { X = left, Y = right, Z = output }),
            "Max" => new Onnxify.Max("binary", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output }),
            _ => new Onnxify.Min("binary", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output }),
        };
        model.Graph.AddNode(node);

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new long[] { 2, 3 };
        var rightValues = new long[] { 3, 2 };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerOutput = opType switch
        {
            "Sub" => eagerLeft - eagerRight,
            "Mul" => eagerLeft * eagerRight,
            "Pow" => eagerLeft.pow(eagerRight),
            "Max" => eagerLeft.maximum(eagerRight),
            _ => eagerLeft.minimum(eagerRight),
        };
        var expected = eagerOutput.data<long>().ToArray();

        Assert.Equal(expected, ExecuteGeneratedInt64BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt64Broadcast(emitted.Value!, leftValues, rightValues));
    }

    [Theory]
    [InlineData("Heaviside")]
    [InlineData("XLogY")]
    public void CompositeBinaryMappingsPreserveFloat64InitializersAndBroadcasting(string mappingName)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var leftInput = model.Graph.AddInput("left", OnnxTensorType.Create<double>([new OnnxDimension<long>(2), new OnnxDimension<long>(1)]));
        var rightInput = model.Graph.AddInput("right", OnnxTensorType.Create<double>([new OnnxDimension<long>(1), new OnnxDimension<long>(2)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([new OnnxDimension<long>(2), new OnnxDimension<long>(2)]));
        model.Graph.AddNode(new OnnxNode(
            mappingName.ToLowerInvariant(),
            mappingName,
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(leftInput.Name), new OnnxEdge(rightInput.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var tree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));

        var emitted = Compiler.GenerateOnnx(tree.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = mappingName == "XLogY" ? new[] { 2d, 0d } : new[] { -1d, 0d };
        var rightValues = mappingName == "XLogY" ? new[] { 2d, double.NaN } : new[] { 0.25d, 0.75d };
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var expectedTensor = mappingName == "Heaviside"
            ? global::TorchSharp.torch.heaviside(left, right)
            : global::TorchSharp.torch.xlogy(left, right);
        var actual = ExecuteOnnxDoubleBroadcast(emitted.Value!, leftValues, rightValues);
        var expected = expectedTensor.data<double>().ToArray();

        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            if (double.IsNaN(expected[index]))
            {
                Assert.True(double.IsNaN(actual[index]));
            }
            else
            {
                Assert.Equal(expected[index], actual[index], 12);
            }
        }

        var imported = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertSpecialDoubleResultsEqual(expected, ExecuteGeneratedDoubleBroadcastModule(generated, leftValues, rightValues));
        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal(actual, ExecuteOnnxDoubleBroadcast(reemitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void IsCloseFloat64MappingKeepsDoublePrecisionToleranceInitializers()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(5) };
        var leftInput = model.Graph.AddInput("left", OnnxTensorType.Create<double>(shape));
        var rightInput = model.Graph.AddInput("right", OnnxTensorType.Create<double>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<bool>(shape));
        model.Graph.AddNode(new OnnxNode(
            "isclose",
            "IsClose",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(leftInput.Name), new OnnxEdge(rightInput.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(1e-5d, Convert.ToDouble(Assert.IsAssignableFrom<OnnxTensor>(emitted.Value!.Graph.GetValue("isclose__rtol_source")).Values[0], System.Globalization.CultureInfo.InvariantCulture));
        Assert.Equal(1e-8d, Convert.ToDouble(Assert.IsAssignableFrom<OnnxTensor>(emitted.Value.Graph.GetValue("isclose__atol_source")).Values[0], System.Globalization.CultureInfo.InvariantCulture));

        var leftValues = new[] { 0.25d, 0.5d, 0.75d, double.PositiveInfinity, double.NaN };
        var rightValues = new[] { 0.250001d, 0.50001d, 0.75d, double.PositiveInfinity, double.NaN };
        using var leftTensor = global::TorchSharp.torch.tensor(leftValues, [5L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var rightTensor = global::TorchSharp.torch.tensor(rightValues, [5L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var expectedTensor = leftTensor.isclose(rightTensor, 1e-5d, 1e-8d, false);
        var expected = expectedTensor.data<bool>().ToArray();
        Assert.Equal(expected, ExecuteOnnxDoubleBoolean(emitted.Value, leftValues, rightValues));
        Assert.Equal(expected, ExecuteGeneratedDoubleBooleanModule(generated, emitted.Value, leftValues, rightValues));

        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("IsClose", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
        var reemitted = Compiler.GenerateOnnx(roundTrip.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal(expected, ExecuteOnnxDoubleBoolean(reemitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void LogitFloat64EpsilonKeepsDoublePrecisionAndRoundTrips()
    {
        const double epsilon = 0.123456789012345d;
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>([new OnnxDimension<long>(5)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([new OnnxDimension<long>(5)]));
        var epsilonInitializer = model.Graph.AddTensor("epsilon", [], [epsilon]);
        model.Graph.AddNode(new OnnxNode(
            "logit",
            "Logit",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name), new OnnxEdge(epsilonInitializer.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var emittedUpperBound = Assert.IsAssignableFrom<OnnxTensor>(emitted.Value!.Graph.GetValue("logit__one_minus_eps_source"));
        Assert.Equal(1d - epsilon, Convert.ToDouble(emittedUpperBound.Values[0], System.Globalization.CultureInfo.InvariantCulture));

        var inputValues = new[] { 0d, epsilon / 2d, 0.5d, 1d - (epsilon / 2d), 1d };
        using var inputTensor = global::TorchSharp.torch.tensor(inputValues, [5L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var expectedTensor = global::TorchSharp.torch.logit(inputTensor, eps: epsilon);
        var expected = expectedTensor.data<double>().ToArray();
        var actual = ExecuteOnnxDoubleUnary(emitted.Value, inputValues);
        AssertCloseDouble(expected, actual);
        AssertCloseDouble(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, emitted.Value));

        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("Logit", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
        var reemitted = Compiler.GenerateOnnx(roundTrip.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(reemitted.Value!, inputValues));
        var roundTripGenerated = Compiler.GenerateSourceCode(roundTrip.Value);
        Assert.True(roundTripGenerated.IsSuccess, FormatDiagnostics(roundTripGenerated.Diagnostics));
        AssertCloseDouble(expected, ExecuteGeneratedDoubleUnaryModule(roundTripGenerated, inputValues, reemitted.Value!));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LogitFloat16CastsConstantsToInputDtypeAndRoundTrips(bool useEpsilon)
    {
        const double epsilon = 0.1d;
        var inputValues = useEpsilon
            ? new[] { 0f, 0.05f, 0.5f, 0.95f, 1f }
            : new[] { 0.1f, 0.25f, 0.5f, 0.75f, 0.9f };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>([new OnnxDimension<long>(inputValues.Length)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([new OnnxDimension<long>(inputValues.Length)]));
        var inputs = new List<OnnxEdge> { new(input.Name) };
        if (useEpsilon)
        {
            inputs.Add(new OnnxEdge(model.Graph.AddTensor("epsilon", [], [epsilon]).Name));
        }

        model.Graph.AddNode(new OnnxNode(
            "logit",
            "Logit",
            "com.onnxify.compiler",
            string.Empty,
            inputs,
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(
            useEpsilon
                ? ["CastLike", "CastLike", "LessOrEqual", "Where", "Less", "Where", "CastLike", "Sub", "Div", "Log"]
                : ["CastLike", "Sub", "Div", "Log"],
            emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = useEpsilon
            ? global::TorchSharp.torch.logit(eagerInput, eps: epsilon)
            : global::TorchSharp.torch.logit(eagerInput);
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        AssertFloat16Close(expected, ExecuteOnnxHalfUnary(emitted.Value, inputValues));

        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("Logit", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(roundTrip.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertFloat16Close(expected, ExecuteGeneratedHalfUnaryModule(generated, inputValues, emitted.Value));
    }

    [Theory]
    [InlineData("Deg2Rad", Math.PI / 180d, new double[] { -180d, 45d, 123.456789012345d })]
    [InlineData("Rad2Deg", 180d / Math.PI, new double[] { -Math.PI, 0.123456789012345d, Math.PI / 4d })]
    public void DegreeRadianFloat64CompositeConstantsRoundTripWithoutNarrowing(
        string mappingName,
        double scale,
        double[] inputValues)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>([new OnnxDimension<long>(inputValues.Length)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([new OnnxDimension<long>(inputValues.Length)]));
        var scaleInitializer = model.Graph.AddTensor("scale", [], [scale]);
        model.Graph.AddNode(new Onnxify.Mul(
            mappingName,
            new Onnxify.MulInputOutputOptions
            {
                A = new OnnxEdge(input.Name),
                B = scaleInitializer,
                C = new OnnxEdge(output.Name),
            }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(mappingName, operation.Descriptor.Name);
        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        var emittedScale = Assert.IsAssignableFrom<OnnxTensor>(reemitted.Value!.Graph.GetValue($"{mappingName}__scale"));
        Assert.Equal(scale, Convert.ToDouble(emittedScale.Values[0], System.Globalization.CultureInfo.InvariantCulture));

        using var inputTensor = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var expectedTensor = mappingName switch
        {
            "Deg2Rad" => global::TorchSharp.torch.deg2rad(inputTensor),
            "Rad2Deg" => global::TorchSharp.torch.rad2deg(inputTensor),
            _ => throw new ArgumentOutOfRangeException(nameof(mappingName)),
        };
        var expected = expectedTensor.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(model, inputValues));
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(reemitted.Value, inputValues));
    }

    [Theory]
    [InlineData("Expm1")]
    public void ErrorFunctionCompositesPreserveFloat64ThroughRuntimeAndRoundTrip(string mappingName)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(3) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        var intermediate = model.Graph.AddValue("intermediate", OnnxTensorType.Create<double>(shape));
        var one = model.Graph.AddTensor("one", [], [1d]);
        if (mappingName == "Erfc")
        {
            var erf = model.Graph.AddValue("erf", OnnxTensorType.Create<double>(shape));
            model.Graph.AddNode(new Onnxify.Erf("erf", new Onnxify.ErfInputOutputOptions
            {
                Input = new OnnxEdge(input.Name),
                Output = erf,
            }));
            model.Graph.AddNode(new Onnxify.Sub("erfc", new Onnxify.SubInputOutputOptions
            {
                A = new OnnxEdge(one.Name),
                B = new OnnxEdge(erf.Name),
                C = new OnnxEdge(output.Name),
            }));
        }
        else
        {
            model.Graph.AddNode(new Onnxify.Exp("exp", new Onnxify.ExpInputOutputOptions
            {
                Input = new OnnxEdge(input.Name),
                Output = intermediate,
            }));
            model.Graph.AddNode(new Onnxify.Sub("expm1", new Onnxify.SubInputOutputOptions
            {
                A = new OnnxEdge(intermediate.Name),
                B = new OnnxEdge(one.Name),
                C = new OnnxEdge(output.Name),
            }));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(mappingName, operation.Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var inputValues = new[] { -1d, 0d, 1d };
        AssertCloseDouble(GetDoubleUnaryEager(mappingName, inputValues), ExecuteGeneratedDoubleUnaryModule(generated, inputValues, model));

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        if (mappingName == "Expm1")
        {
            AssertCloseDouble(GetDoubleUnaryEager(mappingName, inputValues), ExecuteOnnxDoubleUnary(emitted.Value!, inputValues));
        }
        else
        {
            Assert.Equal(["Erf", "Sub"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        }
        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
        var reemitted = Compiler.GenerateOnnx(roundTrip.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        if (mappingName == "Expm1")
        {
            AssertCloseDouble(GetDoubleUnaryEager(mappingName, inputValues), ExecuteOnnxDoubleUnary(reemitted.Value!, inputValues));
        }
        else
        {
            Assert.Equal(["Erf", "Sub"], reemitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        }
    }

    [Theory]
    [InlineData(2, new float[] { -1.236f, -1.234f, 1.236f, 1.234f }, new float[] { -1.24f, -1.23f, 1.24f, 1.23f })]
    [InlineData(-1, new float[] { 123f, 125f, 135f, 145f }, new float[] { 120f, 120f, 140f, 140f })]
    public void RoundWithDecimalsLowersAndRoundTrips(long decimals, float[] inputValues, float[] expectedValues)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return torch.round(input, decimals: {decimals}); }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));
        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal("RoundDecimals", operation.Descriptor.Name);
        Assert.Equal(decimals, Assert.IsType<OnnxAttribute<long>>(Assert.Single(operation.Node.Attributes)).Value);

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "Mul", "Round", "Div"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal(expectedValues, ExecuteOnnxUnary(emitted.Value, inputValues));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = global::TorchSharp.torch.round(eagerInput, decimals: checked((int)decimals));
        Assert.Equal(expectedValues, eagerOutput.data<float>().ToArray());

        var imported = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("RoundDecimals", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expectedValues, ExecuteGeneratedUnaryModule(generated, inputValues, emitted.Value));
        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal(expectedValues, ExecuteOnnxUnary(reemitted.Value!, inputValues));
    }

    [Fact]
    public void RoundWithZeroDecimalsUsesStandardOnnxRound()
    {
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(
            "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.round(input, decimals: 0); }"));
        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal("Round", Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations)).Descriptor.Name);
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Round"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal([-2f, 0f, 2f], ExecuteOnnxUnary(emitted.Value, [-1.5f, 0.5f, 2.1f]));
    }

    [Fact]
    public void RoundFloat16PreservesTiesToEvenAcrossRuntimeAndGeneratedTorchSharp()
    {
        // ONNX Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/round.cc (MLFloat16 registration).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(6) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        model.Graph.AddNode(new Onnxify.Round("round", new Onnxify.RoundInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            Y = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Round", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Round"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var inputValues = new[] { -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.round(eagerInput);
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        Assert.Equal([-2f, -2f, 0f, 0f, 2f, 2f], expected);
        AssertFloat16Close(expected, ExecuteOnnxHalfUnary(emitted.Value, inputValues));
        AssertFloat16Close(expected, ExecuteGeneratedHalfUnaryModule(generated, inputValues, emitted.Value));
    }

    [Fact]
    public void RoundFloat64PreservesTiesToEvenAcrossRuntimeAndGeneratedTorchSharp()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>([6]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([6]));
        model.Graph.AddNode(new Onnxify.Round("round", new Onnxify.RoundInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            Y = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Round", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var inputValues = new[] { -2.5d, -1.5d, -0.5d, 0.5d, 1.5d, 2.5d };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = global::TorchSharp.torch.round(eagerInput);
        var expected = eagerOutput.data<double>().ToArray();
        Assert.Equal([-2d, -2d, 0d, 0d, 2d, 2d], expected);
        Assert.Equal(expected, ExecuteOnnxDoubleUnary(emitted.Value!, inputValues));
        Assert.Equal(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, emitted.Value!));
    }

    [Fact]
    public void ClipFloat16ScalarBoundsMatchRuntimeAndGeneratedTorchSharp()
    {
        var inputValues = new[] { -4f, -1f, 1f, 4f };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>([inputValues.Length]));
        var minimum = model.Graph.AddTensor("minimum", [], [(Half)(-2f)]);
        var maximum = model.Graph.AddTensor("maximum", [], [(Half)2f]);
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([inputValues.Length]));
        model.Graph.AddNode(new Onnxify.Clip("clip", new Onnxify.ClipInputOutputOptions
        {
            Input = input,
            Min = minimum,
            Max = maximum,
            Output = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = eagerInput.clamp(-2f, 2f);
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        AssertFloat16Close(expected, ExecuteOnnxHalfUnary(emitted.Value!, inputValues));
        AssertFloat16Close(expected, ExecuteGeneratedHalfUnaryModule(generated, inputValues, emitted.Value!));
    }

    [Theory]
    [InlineData("Frac")]
    [InlineData("Sinc")]
    public void Float64CompositeUnaryMappingsMatchTorchSharpAndOnnxRuntime(string mappingName)
    {
        var inputValues = mappingName == "Frac"
            ? new[] { -2.5d, -0.25d, 0d, 1.75d, 3.5d }
            : new[] { 0d, 0.25d, 0.5d, 1d, 1.5d };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(inputValues.Length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        if (mappingName == "Frac")
        {
            var absolute = model.Graph.AddValue("absolute", OnnxTensorType.Create<double>(shape));
            var floor = model.Graph.AddValue("floor", OnnxTensorType.Create<double>(shape));
            var sign = model.Graph.AddValue("sign", OnnxTensorType.Create<double>(shape));
            var product = model.Graph.AddValue("product", OnnxTensorType.Create<double>(shape));
            model.Graph.AddNode(new Onnxify.Abs("abs", new Onnxify.AbsInputOutputOptions
            {
                X = new OnnxEdge(input.Name), Y = absolute,
            }));
            model.Graph.AddNode(new Onnxify.Floor("floor", new Onnxify.FloorInputOutputOptions
            {
                X = new OnnxEdge(absolute.Name), Y = floor,
            }));
            model.Graph.AddNode(new Onnxify.Sign("sign", new Onnxify.SignInputOutputOptions
            {
                Input = new OnnxEdge(input.Name), Output = sign,
            }));
            model.Graph.AddNode(new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions
            {
                A = new OnnxEdge(floor.Name), B = new OnnxEdge(sign.Name), C = product,
            }));
            model.Graph.AddNode(new Onnxify.Sub("frac", new Onnxify.SubInputOutputOptions
            {
                A = new OnnxEdge(input.Name), B = new OnnxEdge(product.Name), C = new OnnxEdge(output.Name),
            }));
        }
        else
        {
            var pi = model.Graph.AddTensor("pi", [], [Math.PI]);
            var zero = model.Graph.AddTensor("zero", [], [0d]);
            var one = model.Graph.AddTensor("one", [], [1d]);
            var piInput = model.Graph.AddValue("pi_input", OnnxTensorType.Create<double>(shape));
            var sine = model.Graph.AddValue("sine", OnnxTensorType.Create<double>(shape));
            var ratio = model.Graph.AddValue("ratio", OnnxTensorType.Create<double>(shape));
            var condition = model.Graph.AddValue("condition", OnnxTensorType.Create<bool>(shape));
            model.Graph.AddNode(new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions
            {
                A = new OnnxEdge(input.Name), B = new OnnxEdge(pi.Name), C = piInput,
            }));
            model.Graph.AddNode(new Onnxify.Sin("sine_node", new Onnxify.SinInputOutputOptions
            {
                Input = new OnnxEdge(piInput.Name), Output = sine,
            }));
            model.Graph.AddNode(new Onnxify.Div("divide", new Onnxify.DivInputOutputOptions
            {
                A = new OnnxEdge(sine.Name), B = new OnnxEdge(piInput.Name), C = ratio,
            }));
            model.Graph.AddNode(new Onnxify.Equal("equal", new Onnxify.EqualInputOutputOptions
            {
                A = new OnnxEdge(input.Name), B = new OnnxEdge(zero.Name), C = condition,
            }));
            model.Graph.AddNode(new Onnxify.Where("sinc", new Onnxify.WhereInputOutputOptions
            {
                Condition = new OnnxEdge(condition.Name), X = new OnnxEdge(one.Name), Y = new OnnxEdge(ratio.Name), Output = new OnnxEdge(output.Name),
            }));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = mappingName == "Frac"
            ? global::TorchSharp.torch.frac(eagerInput)
            : global::TorchSharp.torch.sinc(eagerInput);
        var expected = eagerOutput.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(emitted.Value!, inputValues));
        AssertCloseDouble(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, emitted.Value!));
    }

    [Theory]
    [InlineData("Log1p")]
    [InlineData("Log10")]
    [InlineData("Log2")]
    [InlineData("Rsqrt")]
    public void Float64LogarithmicCompositesMatchTorchSharpAndOnnxRuntime(string mappingName)
    {
        var inputValues = mappingName switch
        {
            "Log1p" => new[] { 0.1d, 0.5d, 1d, 3d },
            "Log10" => new[] { 0.1d, 0.5d, 1d, 10d },
            "Log2" => new[] { 0.25d, 0.5d, 1d, 8d },
            _ => new[] { 0.25d, 1d, 4d, 16d },
        };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(inputValues.Length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        if (mappingName == "Log1p")
        {
            var sum = model.Graph.AddValue("sum", OnnxTensorType.Create<double>(shape));
            var one = model.Graph.AddTensor("one", [], [1d]);
            model.Graph.AddNode(new Onnxify.Add("add_one", new Onnxify.AddInputOutputOptions
            {
                A = new OnnxEdge(input.Name), B = new OnnxEdge(one.Name), C = sum,
            }));
            model.Graph.AddNode(new Onnxify.Log("log1p", new Onnxify.LogInputOutputOptions
            {
                Input = new OnnxEdge(sum.Name), Output = new OnnxEdge(output.Name),
            }));
        }
        else if (mappingName is "Log10" or "Log2")
        {
            var logBase = model.Graph.AddTensor("log_base", [], [mappingName == "Log10" ? 10d : 2d]);
            var baseLog = model.Graph.AddValue("base_log", OnnxTensorType.Create<double>(shape));
            var inputLog = model.Graph.AddValue("input_log", OnnxTensorType.Create<double>(shape));
            model.Graph.AddNode(new Onnxify.Log("log_base_node", new Onnxify.LogInputOutputOptions
            {
                Input = new OnnxEdge(logBase.Name), Output = baseLog,
            }));
            model.Graph.AddNode(new Onnxify.Log("log_input_node", new Onnxify.LogInputOutputOptions
            {
                Input = new OnnxEdge(input.Name), Output = inputLog,
            }));
            model.Graph.AddNode(new Onnxify.Div("log_base_divide", new Onnxify.DivInputOutputOptions
            {
                A = new OnnxEdge(inputLog.Name), B = new OnnxEdge(baseLog.Name), C = new OnnxEdge(output.Name),
            }));
        }
        else
        {
            var squareRoot = model.Graph.AddValue("square_root", OnnxTensorType.Create<double>(shape));
            model.Graph.AddNode(new Onnxify.Sqrt("sqrt", new Onnxify.SqrtInputOutputOptions
            {
                X = new OnnxEdge(input.Name), Y = squareRoot,
            }));
            model.Graph.AddNode(new Onnxify.Reciprocal("rsqrt", new Onnxify.ReciprocalInputOutputOptions
            {
                X = new OnnxEdge(squareRoot.Name), Y = new OnnxEdge(output.Name),
            }));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = mappingName switch
        {
            "Log1p" => global::TorchSharp.torch.log1p(eagerInput),
            "Log10" => global::TorchSharp.torch.log10(eagerInput),
            "Log2" => global::TorchSharp.torch.log2(eagerInput),
            _ => global::TorchSharp.torch.rsqrt(eagerInput),
        };
        var expected = eagerOutput.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(emitted.Value!, inputValues));
        AssertCloseDouble(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, emitted.Value!));
    }

    [Fact]
    public void LogAddExpFloat64CompositeMatchesTorchSharpAndOnnxRuntime()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<double>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<double>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([2, 2]));
        var difference = model.Graph.AddValue("difference", OnnxTensorType.Create<double>([2, 2]));
        var absolute = model.Graph.AddValue("absolute", OnnxTensorType.Create<double>([2, 2]));
        var negative = model.Graph.AddValue("negative", OnnxTensorType.Create<double>([2, 2]));
        var exponential = model.Graph.AddValue("exponential", OnnxTensorType.Create<double>([2, 2]));
        var sum = model.Graph.AddValue("sum", OnnxTensorType.Create<double>([2, 2]));
        var logarithm = model.Graph.AddValue("logarithm", OnnxTensorType.Create<double>([2, 2]));
        var maximum = model.Graph.AddValue("maximum", OnnxTensorType.Create<double>([2, 2]));
        var regular = model.Graph.AddValue("regular", OnnxTensorType.Create<double>([2, 2]));
        var leftInfinite = model.Graph.AddValue("left_infinite", OnnxTensorType.Create<bool>([2, 1]));
        var rightInfinite = model.Graph.AddValue("right_infinite", OnnxTensorType.Create<bool>([1, 2]));
        var equal = model.Graph.AddValue("equal", OnnxTensorType.Create<bool>([2, 2]));
        var bothInfinite = model.Graph.AddValue("both_infinite", OnnxTensorType.Create<bool>([2, 2]));
        var sameInfinite = model.Graph.AddValue("same_infinite", OnnxTensorType.Create<bool>([2, 2]));
        var one = model.Graph.AddTensor("one", [], [1d]);
        model.Graph.AddNode(new Onnxify.Sub("subtract", new Onnxify.SubInputOutputOptions
        {
            A = left, B = right, C = difference,
        }));
        model.Graph.AddNode(new Onnxify.Abs("absolute_node", new Onnxify.AbsInputOutputOptions
        {
            X = new OnnxEdge(difference.Name), Y = absolute,
        }));
        model.Graph.AddNode(new Onnxify.Neg("negate", new Onnxify.NegInputOutputOptions
        {
            X = new OnnxEdge(absolute.Name), Y = negative,
        }));
        model.Graph.AddNode(new Onnxify.Exp("exponential_node", new Onnxify.ExpInputOutputOptions
        {
            Input = new OnnxEdge(negative.Name), Output = exponential,
        }));
        model.Graph.AddNode(new Onnxify.Add("add_one", new Onnxify.AddInputOutputOptions
        {
            A = one, B = new OnnxEdge(exponential.Name), C = sum,
        }));
        model.Graph.AddNode(new Onnxify.Log("logarithm_node", new Onnxify.LogInputOutputOptions
        {
            Input = new OnnxEdge(sum.Name), Output = logarithm,
        }));
        model.Graph.AddNode(new Onnxify.Max("maximum_node", new Onnxify.MaxInputOutputOptions
        {
            Data0 = [new OnnxEdge(left.Name), new OnnxEdge(right.Name)], OutputMax = maximum,
        }));
        model.Graph.AddNode(new Onnxify.Add("add_maximum", new Onnxify.AddInputOutputOptions
        {
            A = new OnnxEdge(maximum.Name), B = new OnnxEdge(logarithm.Name), C = regular,
        }));
        model.Graph.AddNode(new Onnxify.IsInf("left_is_inf", new Onnxify.IsInfInputOutputOptions
        {
            X = new OnnxEdge(left.Name), Y = leftInfinite,
        }));
        model.Graph.AddNode(new Onnxify.IsInf("right_is_inf", new Onnxify.IsInfInputOutputOptions
        {
            X = new OnnxEdge(right.Name), Y = rightInfinite,
        }));
        model.Graph.AddNode(new Onnxify.Equal("values_equal", new Onnxify.EqualInputOutputOptions
        {
            A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = equal,
        }));
        model.Graph.AddNode(new Onnxify.And("both_infinite_node", new Onnxify.AndInputOutputOptions
        {
            A = new OnnxEdge(leftInfinite.Name), B = new OnnxEdge(rightInfinite.Name), C = bothInfinite,
        }));
        model.Graph.AddNode(new Onnxify.And("same_infinite_node", new Onnxify.AndInputOutputOptions
        {
            A = new OnnxEdge(bothInfinite.Name), B = new OnnxEdge(equal.Name), C = sameInfinite,
        }));
        model.Graph.AddNode(new Onnxify.Where("logaddexp", new Onnxify.WhereInputOutputOptions
        {
            Condition = new OnnxEdge(sameInfinite.Name), X = new OnnxEdge(left.Name), Y = new OnnxEdge(regular.Name), Output = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("LogAddExp", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { double.NegativeInfinity, 1000d };
        var rightValues = new[] { double.NegativeInfinity, 1000d };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = global::TorchSharp.torch.logaddexp(eagerLeft, eagerRight);
        var expected = eagerOutput.data<double>().ToArray();
        AssertSpecialDoubleResultsEqual(expected, ExecuteOnnxDoubleBroadcast(emitted.Value!, leftValues, rightValues));
        AssertSpecialDoubleResultsEqual(expected, ExecuteGeneratedDoubleBroadcastModule(generated, leftValues, rightValues));
    }

    [Fact]
    public void LogAddExp2Float64CompositeMatchesTorchSharpAndOnnxRuntime()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<double>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<double>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([2, 2]));
        var difference = model.Graph.AddValue("difference", OnnxTensorType.Create<double>([2, 2]));
        var absolute = model.Graph.AddValue("absolute", OnnxTensorType.Create<double>([2, 2]));
        var negative = model.Graph.AddValue("negative", OnnxTensorType.Create<double>([2, 2]));
        var power = model.Graph.AddValue("power", OnnxTensorType.Create<double>([2, 2]));
        var sum = model.Graph.AddValue("sum", OnnxTensorType.Create<double>([2, 2]));
        var logSum = model.Graph.AddValue("log_sum", OnnxTensorType.Create<double>([2, 2]));
        var logTwo = model.Graph.AddValue("log_two", OnnxTensorType.Create<double>([]));
        var logDifference = model.Graph.AddValue("log_difference", OnnxTensorType.Create<double>([2, 2]));
        var maximum = model.Graph.AddValue("maximum", OnnxTensorType.Create<double>([2, 2]));
        var regular = model.Graph.AddValue("regular", OnnxTensorType.Create<double>([2, 2]));
        var leftInfinite = model.Graph.AddValue("left_infinite", OnnxTensorType.Create<bool>([2, 1]));
        var rightInfinite = model.Graph.AddValue("right_infinite", OnnxTensorType.Create<bool>([1, 2]));
        var equal = model.Graph.AddValue("equal", OnnxTensorType.Create<bool>([2, 2]));
        var bothInfinite = model.Graph.AddValue("both_infinite", OnnxTensorType.Create<bool>([2, 2]));
        var sameInfinite = model.Graph.AddValue("same_infinite", OnnxTensorType.Create<bool>([2, 2]));
        var one = model.Graph.AddTensor("one", [], [1d]);
        var two = model.Graph.AddTensor("two", [], [2d]);
        model.Graph.AddNode(new Onnxify.Sub("subtract", new Onnxify.SubInputOutputOptions
        {
            A = left, B = right, C = difference,
        }));
        model.Graph.AddNode(new Onnxify.Abs("absolute_node", new Onnxify.AbsInputOutputOptions
        {
            X = new OnnxEdge(difference.Name), Y = absolute,
        }));
        model.Graph.AddNode(new Onnxify.Neg("negate", new Onnxify.NegInputOutputOptions
        {
            X = new OnnxEdge(absolute.Name), Y = negative,
        }));
        model.Graph.AddNode(new Onnxify.Pow("power_node", new Onnxify.PowInputOutputOptions
        {
            X = two, Y = new OnnxEdge(negative.Name), Z = power,
        }));
        model.Graph.AddNode(new Onnxify.Add("add_one", new Onnxify.AddInputOutputOptions
        {
            A = one, B = new OnnxEdge(power.Name), C = sum,
        }));
        model.Graph.AddNode(new Onnxify.Log("log_sum_node", new Onnxify.LogInputOutputOptions
        {
            Input = new OnnxEdge(sum.Name), Output = logSum,
        }));
        model.Graph.AddNode(new Onnxify.Log("log_two_node", new Onnxify.LogInputOutputOptions
        {
            Input = new OnnxEdge(two.Name), Output = logTwo,
        }));
        model.Graph.AddNode(new Onnxify.Div("log_difference_node", new Onnxify.DivInputOutputOptions
        {
            A = new OnnxEdge(logSum.Name), B = new OnnxEdge(logTwo.Name), C = logDifference,
        }));
        model.Graph.AddNode(new Onnxify.Max("maximum_node", new Onnxify.MaxInputOutputOptions
        {
            Data0 = [new OnnxEdge(left.Name), new OnnxEdge(right.Name)], OutputMax = maximum,
        }));
        model.Graph.AddNode(new Onnxify.Add("add_maximum", new Onnxify.AddInputOutputOptions
        {
            A = new OnnxEdge(maximum.Name), B = new OnnxEdge(logDifference.Name), C = regular,
        }));
        model.Graph.AddNode(new Onnxify.IsInf("left_is_inf", new Onnxify.IsInfInputOutputOptions
        {
            X = new OnnxEdge(left.Name), Y = leftInfinite,
        }));
        model.Graph.AddNode(new Onnxify.IsInf("right_is_inf", new Onnxify.IsInfInputOutputOptions
        {
            X = new OnnxEdge(right.Name), Y = rightInfinite,
        }));
        model.Graph.AddNode(new Onnxify.Equal("values_equal", new Onnxify.EqualInputOutputOptions
        {
            A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = equal,
        }));
        model.Graph.AddNode(new Onnxify.And("both_infinite_node", new Onnxify.AndInputOutputOptions
        {
            A = new OnnxEdge(leftInfinite.Name), B = new OnnxEdge(rightInfinite.Name), C = bothInfinite,
        }));
        model.Graph.AddNode(new Onnxify.And("same_infinite_node", new Onnxify.AndInputOutputOptions
        {
            A = new OnnxEdge(bothInfinite.Name), B = new OnnxEdge(equal.Name), C = sameInfinite,
        }));
        model.Graph.AddNode(new Onnxify.Where("logaddexp2", new Onnxify.WhereInputOutputOptions
        {
            Condition = new OnnxEdge(sameInfinite.Name), X = new OnnxEdge(left.Name), Y = new OnnxEdge(regular.Name), Output = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("LogAddExp2", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { double.NegativeInfinity, 1000d };
        var rightValues = new[] { double.NegativeInfinity, 1000d };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = global::TorchSharp.torch.logaddexp2(eagerLeft, eagerRight);
        var expected = eagerOutput.data<double>().ToArray();
        AssertSpecialDoubleResultsEqual(expected, ExecuteOnnxDoubleBroadcast(emitted.Value!, leftValues, rightValues));
        AssertSpecialDoubleResultsEqual(expected, ExecuteGeneratedDoubleBroadcastModule(generated, leftValues, rightValues));
    }

    [Fact]
    public void RoundWithDecimalsFloat16UsesCastLikeScaleAndMatchesTorchSharp()
    {
        // ONNX Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/round.cc registers Round for MLFloat16.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        model.Graph.AddNode(new OnnxNode(
            "round_decimals",
            "RoundDecimals",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            [new OnnxAttribute<long>("decimals", 2L)]));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "Mul", "Round", "Div"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var inputValues = new[] { -1.236f, -1.234f, 1.236f, 1.234f };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.round(eagerInput, decimals: 2);
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        AssertClose(expected, ExecuteGeneratedHalfUnaryModule(generated, inputValues, model));
        AssertClose(expected, ExecuteOnnxHalfUnary(emitted.Value, inputValues));
    }

    [Fact]
    public void RoundWithDecimalsFloat64PreservesPrecisionThroughCastLikeScale()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        model.Graph.AddNode(new OnnxNode(
            "round_decimals",
            "RoundDecimals",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            [new OnnxAttribute<long>("decimals", 2L)]));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "Mul", "Round", "Div"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var inputValues = new[] { -1.236d, -1.234d, 1.236d, 1.234d };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = global::TorchSharp.torch.round(eagerInput, decimals: 2);
        var expected = eagerOutput.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, model));
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(emitted.Value, inputValues));
    }

    [Theory]
    [InlineData(5L)]
    [InlineData(-8L)]
    public void ImportedRoundDecimalsRejectsScaleOutsideFloat16Range(long decimals)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(1) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        model.Graph.AddNode(new OnnxNode(
            "round_decimals",
            "RoundDecimals",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            [new OnnxAttribute<long>("decimals", decimals)]));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.False(emitted.IsSuccess);
        Assert.Contains("outside the supported range for the input tensor dtype", FormatDiagnostics(emitted.Diagnostics), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(2L, new float[] { -1.236f, -1.234f, 1.236f, 1.234f }, new float[] { -1.24f, -1.23f, 1.24f, 1.23f })]
    [InlineData(-1L, new float[] { 123f, 125f, 135f, 145f }, new float[] { 120f, 120f, 140f, 140f })]
    public void TorchLibRoundDecimalsCastLikePowPatternImportsAndRoundTrips(long decimals, float[] inputValues, float[] expectedValues)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(inputValues.Length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(shape));
        var ten = model.Graph.AddTensor("ten", [], [10f]);
        var decimalsValue = model.Graph.AddTensor("decimals", [], [decimals]);
        var tenLike = model.Graph.AddValue("ten_like", OnnxTensorType.Create<float>([]));
        var decimalsLike = model.Graph.AddValue("decimals_like", OnnxTensorType.Create<float>([]));
        var scale = model.Graph.AddValue("scale", OnnxTensorType.Create<float>([]));
        var scaled = model.Graph.AddValue("scaled", OnnxTensorType.Create<float>(shape));
        var rounded = model.Graph.AddValue("rounded", OnnxTensorType.Create<float>(shape));
        model.Graph.AddNode(new Onnxify.CastLike("cast_ten", new Onnxify.CastLikeInputOutputOptions
        {
            Input = new OnnxEdge(ten.Name),
            TargetType = new OnnxEdge(input.Name),
            Output = new OnnxEdge(tenLike.Name),
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.CastLike("cast_decimals", new Onnxify.CastLikeInputOutputOptions
        {
            Input = new OnnxEdge(decimalsValue.Name),
            TargetType = new OnnxEdge(input.Name),
            Output = new OnnxEdge(decimalsLike.Name),
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.Pow("pow", new Onnxify.PowInputOutputOptions
        {
            X = new OnnxEdge(tenLike.Name),
            Y = new OnnxEdge(decimalsLike.Name),
            Z = new OnnxEdge(scale.Name),
        }));
        model.Graph.AddNode(new Onnxify.Mul("mul", new Onnxify.MulInputOutputOptions
        {
            A = new OnnxEdge(input.Name),
            B = new OnnxEdge(scale.Name),
            C = new OnnxEdge(scaled.Name),
        }));
        model.Graph.AddNode(new Onnxify.Round("round", new Onnxify.RoundInputOutputOptions
        {
            X = new OnnxEdge(scaled.Name),
            Y = new OnnxEdge(rounded.Name),
        }));
        model.Graph.AddNode(new Onnxify.Div("div", new Onnxify.DivInputOutputOptions
        {
            A = new OnnxEdge(rounded.Name),
            B = new OnnxEdge(scale.Name),
            C = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("RoundDecimals", operation.Descriptor.Name);
        Assert.Equal(decimals, Assert.IsType<OnnxAttribute<long>>(Assert.Single(operation.Node.Attributes)).Value);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expectedValues, ExecuteGeneratedUnaryModule(generated, inputValues, model));

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "Mul", "Round", "Div"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        Assert.Equal(expectedValues, ExecuteOnnxUnary(emitted.Value, inputValues));
        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("RoundDecimals", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
    }

    [Fact]
    public void TorchLibSincCastLikePatternImportsAndRoundTrips()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(shape));
        var pi = model.Graph.AddTensor("pi", [], [Math.PI]);
        var zero = model.Graph.AddTensor("zero", [], [0L]);
        var one = model.Graph.AddTensor("one", [], [1L]);
        var piLike = model.Graph.AddValue("pi_like", OnnxTensorType.Create<float>([]));
        var piInput = model.Graph.AddValue("pi_input", OnnxTensorType.Create<float>(shape));
        var zeroLike = model.Graph.AddValue("zero_like", OnnxTensorType.Create<float>([]));
        var condition = model.Graph.AddValue("condition", OnnxTensorType.Create<bool>(shape));
        var oneLike = model.Graph.AddValue("one_like", OnnxTensorType.Create<float>([]));
        var sine = model.Graph.AddValue("sine", OnnxTensorType.Create<float>(shape));
        var ratio = model.Graph.AddValue("ratio", OnnxTensorType.Create<float>(shape));
        model.Graph.AddNode(new Onnxify.CastLike("cast_pi", new Onnxify.CastLikeInputOutputOptions
        {
            Input = new OnnxEdge(pi.Name),
            TargetType = new OnnxEdge(input.Name),
            Output = new OnnxEdge(piLike.Name),
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions
        {
            A = new OnnxEdge(input.Name), B = new OnnxEdge(piLike.Name), C = new OnnxEdge(piInput.Name),
        }));
        model.Graph.AddNode(new Onnxify.CastLike("cast_zero", new Onnxify.CastLikeInputOutputOptions
        {
            Input = new OnnxEdge(zero.Name),
            TargetType = new OnnxEdge(input.Name),
            Output = new OnnxEdge(zeroLike.Name),
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.Equal("equal", new Onnxify.EqualInputOutputOptions
        {
            A = new OnnxEdge(input.Name), B = new OnnxEdge(zeroLike.Name), C = new OnnxEdge(condition.Name),
        }));
        model.Graph.AddNode(new Onnxify.CastLike("cast_one", new Onnxify.CastLikeInputOutputOptions
        {
            Input = new OnnxEdge(one.Name),
            TargetType = new OnnxEdge(input.Name),
            Output = new OnnxEdge(oneLike.Name),
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.Sin("sin", new Onnxify.SinInputOutputOptions
        {
            Input = new OnnxEdge(piInput.Name), Output = new OnnxEdge(sine.Name),
        }));
        model.Graph.AddNode(new Onnxify.Div("divide", new Onnxify.DivInputOutputOptions
        {
            A = new OnnxEdge(sine.Name), B = new OnnxEdge(piInput.Name), C = new OnnxEdge(ratio.Name),
        }));
        model.Graph.AddNode(new Onnxify.Where("where", new Onnxify.WhereInputOutputOptions
        {
            Condition = new OnnxEdge(condition.Name), X = new OnnxEdge(oneLike.Name),
            Y = new OnnxEdge(ratio.Name), Output = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Sinc", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var values = new[] { -1f, 0f, 0.5f, 1f };
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertClose([0f, 1f, 0.6366198f, 0f], ExecuteGeneratedUnaryModule(generated, values, model));

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Mul", "Sin", "Div", "Equal", "Where"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        AssertClose([0f, 1f, 0.6366198f, 0f], ExecuteOnnxUnary(emitted.Value, values));
        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("Sinc", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
    }

    [Theory]
    [InlineData("torch.round(input, decimals: decimals)")]
    [InlineData("input.round(decimals: decimals)")]
    [InlineData("torch.round(input, decimals: 100)")]
    public void RoundWithUnsupportedDecimalsAreRejected(string call)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, int decimals) {{ return {call}; }}";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));
        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.NotNull(diagnostic.Span);

        var yValues = new[] { float.NaN, float.PositiveInfinity, float.PositiveInfinity };
        var xValues = new[] { 1f, float.PositiveInfinity, float.NegativeInfinity };
        using var y = global::TorchSharp.torch.tensor(yValues);
        using var x = global::TorchSharp.torch.tensor(xValues);
        using var eager = global::TorchSharp.torch.atan2(y, x);
        var eagerValues = eager.data<float>().ToArray();
        Assert.True(float.IsNaN(eagerValues[0]));
        Assert.Equal(MathF.PI / 4f, eagerValues[1]);
        Assert.Equal(3f * MathF.PI / 4f, eagerValues[2]);
    }

    private static double[] GetDoubleUnaryEager(string mappingName, double[] inputValues)
    {
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = mappingName switch
        {
            "Erfc" => global::TorchSharp.torch.erfc(input),
            "Expm1" => global::TorchSharp.torch.expm1(input),
            _ => throw new ArgumentOutOfRangeException(nameof(mappingName)),
        };
        return output.data<double>().ToArray();
    }

    [Fact]
    public void TruncMappingLowersToRuntimeSupportedOnnxAndDeclaresItsDirection()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_trunc, covered by tests/function_libs/torch_lib/ops_test_data.py (trunc).
        // ONNX Runtime primitives: providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Abs/Floor/Mul) and providers/cpu/math/sign_test.cc (MathOpTest.Sign_float).
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return input.trunc(); }";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));
        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal("Trunc", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Abs", "Floor", "Sign", "Mul"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        var inputValues = new[] { -1.9f, 0.5f, 2.1f, float.NegativeInfinity, float.PositiveInfinity, float.NaN };
        var expectedValues = ExecuteOnnxUnary(emitted.Value, inputValues);
        AssertClose([-1f, 0f, 2f, float.NegativeInfinity, float.PositiveInfinity, float.NaN], expectedValues);
        AssertClose(expectedValues, AssertCompositeRoundTrip(emitted.Value, "Trunc", inputValues));
    }

    [Fact]
    public void TruncImportsPreviousModSubLoweringAndReemitsCanonicalOnnx()
    {
        // Compatibility fixture for models emitted before Trunc used the ONNXScript Floor(Abs(x)) * Sign(x) lowering.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var remainder = model.Graph.AddValue("remainder", OnnxTensorType.Create<float>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(shape));
        var one = model.Graph.AddTensor("one", [], [1f]);
        model.Graph.AddNode(new Onnxify.Mod("truncate_mod", new Onnxify.ModInputOutputOptions
        {
            A = input,
            B = one,
            Fmod = 1,
            C = new OnnxEdge(remainder.Name),
        }));
        model.Graph.AddNode(new Onnxify.Sub("truncate_sub", new Onnxify.SubInputOutputOptions
        {
            A = new OnnxEdge(input.Name),
            B = new OnnxEdge(remainder.Name),
            C = new OnnxEdge(output.Name),
        }));

        var inputValues = new[] { -1.9f, 0.5f, 2.1f, -2.1f };
        var expected = new[] { -1f, 0f, 2f, -2f };
        AssertClose(expected, ExecuteOnnxUnary(model, inputValues));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Trunc", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);

        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal(["Abs", "Floor", "Sign", "Mul"], reemitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        AssertClose(expected, ExecuteOnnxUnary(reemitted.Value, inputValues));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertClose(expected, ExecuteGeneratedComposite(generated, [inputValues], model));
    }

    [Fact]
    public void Exp2PatternRejectsChangedConstantsAndEscapedIntermediateValues()
    {
        var changedConstant = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var changedInput = changedConstant.Graph.AddInput("input", OnnxTensorType.Create<float>([3]));
        var changedOutput = changedConstant.Graph.AddOutput("output", OnnxTensorType.Create<float>([3]));
        var three = changedConstant.Graph.AddTensor("three", [], [3f]);
        changedConstant.Graph.AddNode(new Onnxify.Pow(
            "power",
            new Onnxify.PowInputOutputOptions
            {
                X = three,
                Y = changedInput,
                Z = changedOutput,
            }));

        var changedTree = Compiler.CreateTreeFromOnnx(changedConstant);
        Assert.True(changedTree.IsSuccess, FormatDiagnostics(changedTree.Diagnostics));
        Assert.DoesNotContain(changedTree.Value!.Operations.OfType<CompilerOnnxStep>(),
            static operation => operation.Descriptor.Name == "Exp2");
        Assert.Equal("Pow", Assert.IsType<CompilerOnnxStep>(Assert.Single(changedTree.Value.Operations)).Descriptor.Name);

        var escapedIntermediate = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = escapedIntermediate.Graph.AddInput("input", OnnxTensorType.Create<float>([3]));
        var output = escapedIntermediate.Graph.AddOutput("output", OnnxTensorType.Create<float>([3]));
        var extraOutput = escapedIntermediate.Graph.AddOutput("extra_output", OnnxTensorType.Create<float>([3]));
        var one = escapedIntermediate.Graph.AddTensor("one", [], [1f]);
        var sum = new OnnxEdge("sum");
        escapedIntermediate.Graph.AddNode(new Onnxify.Add(
            "add",
            new Onnxify.AddInputOutputOptions
            {
                A = input,
                B = one,
                C = sum,
            }));
        escapedIntermediate.Graph.AddNode(new Onnxify.Log(
            "log",
            new Onnxify.LogInputOutputOptions
            {
                Input = sum,
                Output = output,
            }));
        escapedIntermediate.Graph.AddNode(new Onnxify.Neg(
            "negate",
            new Onnxify.NegInputOutputOptions
            {
                X = sum,
                Y = extraOutput,
            }));

        var escapedTree = Compiler.CreateTreeFromOnnx(escapedIntermediate);
        Assert.True(escapedTree.IsSuccess, FormatDiagnostics(escapedTree.Diagnostics));
        Assert.DoesNotContain(escapedTree.Value!.Operations.OfType<CompilerOnnxStep>(),
            static operation => operation.Descriptor.Name == "Log1p");
        Assert.Equal(["Add", "Log", "Neg"], escapedTree.Value.Operations
            .OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Descriptor.Name));
    }

    [Fact]
    public void Exp2CompositeRejectsIntegerInputWithTorchLibTypeDiagnostic()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<int>([3]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([3]));
        var two = model.Graph.AddTensor("two", [], [2f]);
        model.Graph.AddNode(new Onnxify.Pow(
            "power",
            new Onnxify.PowInputOutputOptions
            {
                X = two,
                Y = input,
                Z = output,
            }));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("supports Float16/Float32/Float64 tensor inputs", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Log1p")]
    [InlineData("Log10")]
    [InlineData("Log2")]
    [InlineData("Rsqrt")]
    public void CompositeUnaryMappingsRejectFloat16WhenCpuComponentsDoNotSupportIt(string mappingName)
    {
        // ONNX Runtime CPU has no Float16 registration for Log, Sqrt, or Reciprocal in element_wise_ops.cc.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>([3]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([3]));
        if (mappingName == "Rsqrt")
        {
            var squareRoot = model.Graph.AddValue("square_root", OnnxTensorType.Create<Half>([3]));
            model.Graph.AddNode(new Onnxify.Sqrt("sqrt", new Onnxify.SqrtInputOutputOptions
            {
                X = input,
                Y = squareRoot,
            }));
            model.Graph.AddNode(new Onnxify.Reciprocal("reciprocal", new Onnxify.ReciprocalInputOutputOptions
            {
                X = new OnnxEdge(squareRoot.Name),
                Y = new OnnxEdge(output.Name),
            }));
        }
        else if (mappingName == "Log1p")
        {
            var one = model.Graph.AddTensor("one", [], [(Half)1f]);
            var sum = model.Graph.AddValue("sum", OnnxTensorType.Create<Half>([3]));
            model.Graph.AddNode(new Onnxify.Add("add_one", new Onnxify.AddInputOutputOptions
            {
                A = input,
                B = one,
                C = sum,
            }));
            model.Graph.AddNode(new Onnxify.Log("log", new Onnxify.LogInputOutputOptions
            {
                Input = new OnnxEdge(sum.Name),
                Output = new OnnxEdge(output.Name),
            }));
        }
        else
        {
            var logBase = model.Graph.AddTensor("log_base", [], [(Half)(mappingName == "Log10" ? 10f : 2f)]);
            var baseLog = model.Graph.AddValue("base_log", OnnxTensorType.Create<Half>([]));
            var inputLog = model.Graph.AddValue("input_log", OnnxTensorType.Create<Half>([3]));
            model.Graph.AddNode(new Onnxify.Log("log_base_node", new Onnxify.LogInputOutputOptions
            {
                Input = logBase,
                Output = baseLog,
            }));
            model.Graph.AddNode(new Onnxify.Log("log_input_node", new Onnxify.LogInputOutputOptions
            {
                Input = input,
                Output = inputLog,
            }));
            model.Graph.AddNode(new Onnxify.Div("divide", new Onnxify.DivInputOutputOptions
            {
                A = new OnnxEdge(inputLog.Name),
                B = new OnnxEdge(baseLog.Name),
                C = new OnnxEdge(output.Name),
            }));
        }

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("Float16", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Lerp", 3)]
    [InlineData("LogAddExp", 2)]
    [InlineData("LogAddExp2", 2)]
    public void CompositeTensorMappingsRejectFloat16WithoutSupportedCpuDecomposition(string mappingName, int inputCount)
    {
        // Lerp also uses Less and Where, whose CPU/TorchLib intersection excludes Float16; LogAddExp variants use Float16-unsupported math components.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var type = OnnxTensorType.Create<Half>([2]);
        var inputs = Enumerable.Range(0, inputCount)
            .Select(index => model.Graph.AddInput($"input{index}", type))
            .ToArray();
        var output = model.Graph.AddOutput("output", type);
        model.Graph.AddNode(new OnnxNode(
            $"unsupported_{mappingName.ToLowerInvariant()}",
            mappingName,
            "com.onnxify.compiler",
            string.Empty,
            inputs.Select(static input => (IOnnxGraphEdge)new OnnxEdge(input.Name)),
            [new OnnxEdge(output.Name)],
            []));

        var result = Compiler.CreateTreeFromOnnx(model);

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("Float16", StringComparison.Ordinal));
    }

    [Fact]
    public void CompositePatternsRejectChangedConnectionsAndAttributes()
    {
        const string unarySource = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.log1p(input); }";
        var unaryTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(unarySource));
        Assert.True(unaryTree.IsSuccess, FormatDiagnostics(unaryTree.Diagnostics));
        var unaryModel = Compiler.GenerateOnnx(unaryTree.Value!);
        Assert.True(unaryModel.IsSuccess, FormatDiagnostics(unaryModel.Diagnostics));
        var log = Assert.Single(unaryModel.Value!.Graph.Nodes.OfType<Onnxify.Log>());
        log.Input = new OnnxEdge("input");

        var connectionNearMiss = Compiler.CreateTreeFromOnnx(unaryModel.Value);
        Assert.True(connectionNearMiss.IsSuccess, FormatDiagnostics(connectionNearMiss.Diagnostics));
        Assert.DoesNotContain(connectionNearMiss.Value!.Operations.OfType<CompilerOnnxStep>(),
            static operation => operation.Descriptor.Name == "Log1p");

        const string binarySource = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) { return torch.logaddexp(left, right); }";
        var binaryTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(binarySource));
        Assert.True(binaryTree.IsSuccess, FormatDiagnostics(binaryTree.Diagnostics));
        var binaryModel = Compiler.GenerateOnnx(binaryTree.Value!);
        Assert.True(binaryModel.IsSuccess, FormatDiagnostics(binaryModel.Diagnostics));
        var isInf = binaryModel.Value!.Graph.Nodes.OfType<Onnxify.IsInf>().First();
        isInf.DetectNegative = 0;

        var attributeNearMiss = Compiler.CreateTreeFromOnnx(binaryModel.Value);
        Assert.True(attributeNearMiss.IsSuccess, FormatDiagnostics(attributeNearMiss.Diagnostics));
        Assert.DoesNotContain(attributeNearMiss.Value!.Operations.OfType<CompilerOnnxStep>(),
            static operation => operation.Descriptor.Name == "LogAddExp");
    }

    [Fact]
    public void RemainderMappingLowersToRuntimeSupportedOnnxAndMatchesTorchSharp()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (TorchLibOpInfo("remainder", core_ops.aten_remainder)).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (ModOpTest.Int32_mixed_sign and ModOpTest.Int32_mod_bcast).
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) { return left.remainder(right); }";
        var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("Mod", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Div", "Floor", "Mul", "Sub"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var leftValues = new[] { -5.5f, 5.5f, -5.5f, 5.5f, -2.5f, 2.5f };
        var rightValues = new[] { 2f, -2f, 3f };
        var expected = new[] { 0.5f, -0.5f, 0.5f, 1.5f, -0.5f, 2.5f };
        AssertClose(expected, ExecuteOnnx(emitted.Value, leftValues, [2, 3], rightValues, [3]));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertClose(expected, ExecuteGeneratedModule(generated, leftValues, rightValues));
    }

    [Fact]
    public void RemainderScalarOverloadsMatchTorchSharpAndOnnxRuntime()
    {
        // TorchLib converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_remainder Tensor/Scalar and Scalar/Tensor forms.
        // Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops_test.cc (Mod floor-remainder kernel).
        var inputValues = new[] { -5.5f, 5.5f, -2.5f, 2.5f };
        var cases = new[]
        {
            (Call: "torch.remainder(input, 2f)", ScalarFirst: false, Expected: new[] { 0.5f, 1.5f, 1.5f, 0.5f }),
            (Call: "torch.remainder(2f, input)", ScalarFirst: true, Expected: new[] { -3.5f, 2f, -0.5f, 2f }),
            (Call: "input.remainder(2f)", ScalarFirst: false, Expected: new[] { 0.5f, 1.5f, 1.5f, 0.5f }),
        };

        foreach (var testCase in cases)
        {
            var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {testCase.Call}; }}";
            var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));
            Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
            var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
            Assert.Equal("Mod", operation.Descriptor.Name);
            Assert.Single(tree.Value.Initializers);

            var emitted = Compiler.GenerateOnnx(tree.Value);
            Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
            Assert.Equal(["Div", "Floor", "Mul", "Sub"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
            AssertClose(testCase.Expected, ExecuteOnnxScalar(emitted.Value, inputValues));

            using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
            using var eagerOutput = testCase.ScalarFirst
                ? global::TorchSharp.torch.remainder(2f, eagerInput)
                : global::TorchSharp.torch.remainder(eagerInput, 2f);
            AssertClose(testCase.Expected, eagerOutput.data<float>().ToArray());

            var generated = Compiler.GenerateSourceCode(tree.Value);
            Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
            AssertClose(testCase.Expected, ExecuteGeneratedModule(generated, inputValues, null, emitted.Value));
        }
    }

    [Fact]
    public void Float64RemainderImportMatchesGeneratedTorchSharpAndOnnxRuntime()
    {
        var imported = Compiler.CreateTreeFromOnnx(CreateTypedModModel("Float64", "Float64", fmod: 0));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Mod", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Div", "Floor", "Mul", "Sub"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var leftValues = new[] { -5.5d, 5.5d };
        var rightValues = new[] { 2d, -2d };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = eagerLeft.remainder(eagerRight);
        var expected = eagerOutput.data<double>().ToArray();

        AssertCloseDouble(expected, ExecuteGeneratedDoubleBroadcastModule(generated, leftValues, rightValues));
        AssertCloseDouble(expected, ExecuteOnnxDoubleBroadcast(emitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void RemainderAndFmodImportPreserveTheirDistinctTorchSemantics()
    {
        var model = CreateModModel(fmod: 0);
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("Mod", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("left.remainder(right)", generated.SourceCode());

        var fmodModel = CreateModModel(fmod: 1);
        var fmodImported = Compiler.CreateTreeFromOnnx(fmodModel);
        Assert.True(fmodImported.IsSuccess, FormatDiagnostics(fmodImported.Diagnostics));
        var fmodOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(fmodImported.Value!.Operations));
        Assert.Equal("Fmod", fmodOperation.Descriptor.Name);
        var fmodSource = Compiler.GenerateSourceCode(fmodImported.Value);
        Assert.True(fmodSource.IsSuccess, FormatDiagnostics(fmodSource.Diagnostics));
        Assert.Contains("torch.fmod(left, right)", fmodSource.SourceCode());
        var fmodReemitted = Compiler.GenerateOnnx(fmodImported.Value);
        Assert.True(fmodReemitted.IsSuccess, FormatDiagnostics(fmodReemitted.Diagnostics));
        Assert.Equal(1L, Assert.IsType<Onnxify.Mod>(Assert.Single(fmodReemitted.Value!.Graph.Nodes)).Fmod);
    }

    [Fact]
    public void FmodMappingUsesOnnxFmodSemanticsAndMatchesTorchSharp()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (TorchLibOpInfo("fmod", core_ops.aten_fmod)).
        // ONNX Runtime kernel: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (ModOpTest).
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) { return torch.fmod(left, right); }";
        var imported = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("Fmod", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var mod = Assert.IsType<Onnxify.Mod>(Assert.Single(emitted.Value!.Graph.Nodes));
        Assert.Equal(1L, mod.Fmod);

        var leftValues = new[] { -5.5f, 5.5f, -5.5f, 5.5f, -2.5f, 2.5f };
        var rightValues = new[] { 2f, -2f, 3f };
        var expected = new[] { -1.5f, 1.5f, -2.5f, 1.5f, -0.5f, 2.5f };
        AssertClose(expected, ExecuteOnnx(emitted.Value, leftValues, [2, 3], rightValues, [3]));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertClose(expected, ExecuteGeneratedModule(generated, leftValues, rightValues));
    }

    [Fact]
    public void FmodScalarOverloadsLowerToTypedOnnxInitializers()
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_fmod (Tensor/Scalar and Scalar/Tensor overloads).
        // Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (Mod fmod=1).
        var values = new[] { -5.5f, 5.5f, -2.5f, 2.5f };
        var cases = new[]
        {
            (Call: "torch.fmod(input, 2f)", Expected: new[] { -1.5f, 1.5f, -0.5f, 0.5f }),
            (Call: "torch.fmod(2f, input)", Expected: new[] { 2f, 2f, 2f, 2f }),
        };

        foreach (var testCase in cases)
        {
            var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(
                $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {testCase.Call}; }}"));
            Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
            var emitted = Compiler.GenerateOnnx(tree.Value!);
            Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
            var mod = Assert.IsType<Onnxify.Mod>(Assert.Single(emitted.Value!.Graph.Nodes));
            Assert.Equal(1L, mod.Fmod);
            Assert.Single(emitted.Value.Graph.Initializers);

            using var input = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
            using var expected = testCase.Call.StartsWith("torch.fmod(input", StringComparison.Ordinal)
                ? global::TorchSharp.torch.fmod(input, 2f)
                : global::TorchSharp.torch.fmod(2f, input);
            AssertClose(testCase.Expected, expected.data<float>().ToArray());
            AssertClose(testCase.Expected, ExecuteOnnxScalar(emitted.Value, values));

            var generated = Compiler.GenerateSourceCode(tree.Value!);
            Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
            AssertClose(testCase.Expected, ExecuteGeneratedModule(generated, values, null, emitted.Value));
        }
    }

    [Fact]
    public void FmodFloat64ImportPreservesDtypeThroughOnnxAndGeneratedTorchSharp()
    {
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (ModOpTest.Fmod_double_mixed_sign).
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (TorchLibOpInfo("fmod", core_ops.aten_fmod)).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<double>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<double>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([2, 2]));
        model.Graph.AddNode(new Onnxify.Mod("fmod", new Onnxify.ModInputOutputOptions
        {
            A = left, B = right, Fmod = 1, C = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Fmod", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));

        var leftValues = new[] { -5.5d, 5.5d };
        var rightValues = new[] { 2d, -2d };
        using var leftTensor = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var rightTensor = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var expectedTensor = global::TorchSharp.torch.fmod(leftTensor, rightTensor);
        var expected = expectedTensor.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteGeneratedDoubleBroadcastModule(generated, leftValues, rightValues));
        AssertCloseDouble(expected, ExecuteOnnxDoubleBroadcast(model, leftValues, rightValues));

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(1L, Assert.IsType<Onnxify.Mod>(Assert.Single(emitted.Value!.Graph.Nodes)).Fmod);
        AssertCloseDouble(expected, ExecuteOnnxDoubleBroadcast(emitted.Value, leftValues, rightValues));
    }

    [Fact]
    public void FmodFloat16ImportPreservesDtypeAndMatchesOnnxRuntimeAndTorchSharp()
    {
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (ModOpTest.Fmod_float16_mixed_sign).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<Half>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<Half>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([2, 2]));
        model.Graph.AddNode(new Onnxify.Mod("fmod", new Onnxify.ModInputOutputOptions
        {
            A = left, B = right, Fmod = 1, C = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Fmod", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { -5.5f, 5.5f };
        var rightValues = new[] { 2f, -2f };
        using var leftTensor = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var rightTensor = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var expectedTensor = global::TorchSharp.torch.fmod(leftTensor, rightTensor);
        var expected = expectedTensor.data<Half>().Select(static value => (float)value).ToArray();
        var actual = ExecuteOnnxHalfBroadcast(emitted.Value!, leftValues, rightValues);
        AssertClose(expected, actual);
    }

    [Fact]
    public void FmodInt32ImportPreservesDtypeThroughOnnxAndGeneratedTorchSharp()
    {
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (ModOpTest.Int32_mixed_sign_fmod).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2, 2]));
        model.Graph.AddNode(new Onnxify.Mod("fmod", new Onnxify.ModInputOutputOptions
        {
            A = left, B = right, Fmod = 1, C = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Fmod", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { -5, 5 };
        var rightValues = new[] { 2, -2 };
        using var leftTensor = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var rightTensor = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var expectedTensor = global::TorchSharp.torch.fmod(leftTensor, rightTensor);
        var expected = expectedTensor.data<int>().ToArray();
        Assert.Equal(expected, ExecuteGeneratedInt32BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt32Broadcast(emitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void FmodInt64ImportPreservesDtypeThroughOnnxAndGeneratedTorchSharp()
    {
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (ModOpTest.Int64_mixed_sign_fmod).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<long>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<long>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<long>([2, 2]));
        model.Graph.AddNode(new Onnxify.Mod("fmod", new Onnxify.ModInputOutputOptions
        {
            A = left, B = right, Fmod = 1, C = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Fmod", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { -5L, 5L };
        var rightValues = new[] { 2L, -2L };
        using var leftTensor = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var rightTensor = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var expectedTensor = global::TorchSharp.torch.fmod(leftTensor, rightTensor);
        var expected = expectedTensor.data<long>().ToArray();
        Assert.Equal(expected, ExecuteGeneratedInt64BroadcastModule(generated, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt64Broadcast(emitted.Value!, leftValues, rightValues));
    }

    [Fact]
    public void FmodRemainingTorchLibIntegerTypesMatchOnnxRuntimeAndTorchSharp()
    {
        AssertFmodIntegerType(
            new sbyte[] { -5, 5 }, new sbyte[] { 2, -2 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
            static tensor => tensor.data<sbyte>().ToArray());
        AssertFmodIntegerType(
            new short[] { -5, 5 }, new short[] { 2, -2 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int16),
            static tensor => tensor.data<short>().ToArray());
        AssertFmodIntegerType(
            new byte[] { 5, 8 }, new byte[] { 2, 3 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Byte),
            static tensor => tensor.data<byte>().ToArray());
    }

    [Theory]
    [InlineData("Float16")]
    [InlineData("BFloat16")]
    [InlineData("Boolean")]
    [InlineData("UInt16")]
    public void RemainderRejectsTypesOutsideItsTorchAndCpuIntersection(string elementType)
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py (aten_remainder uses TTensor but decomposes floats through Div/Floor).
        // Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (EnabledModTypes) and CPU Floor registrations.
        var result = Compiler.CreateTreeFromOnnx(CreateTypedModModel(elementType, elementType, fmod: 0));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("TorchLib remainder decomposition", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("BFloat16")]
    [InlineData("Boolean")]
    [InlineData("UInt16")]
    public void FmodRejectsTypesOutsideItsTorchAndCpuIntersection(string elementType)
    {
        // Torch converter: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_fmod (TRealOrUInt8).
        // Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (EnabledModTypes).
        var result = Compiler.CreateTreeFromOnnx(CreateTypedModModel(elementType, elementType, fmod: 1));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("supports", StringComparison.Ordinal));
    }

    [Fact]
    public void RemainderAndFmodRejectMismatchedTensorInputTypes()
    {
        foreach (var fmod in new long[] { 0, 1 })
        {
            var result = Compiler.CreateTreeFromOnnx(CreateTypedModModel("Int32", "Int64", fmod));

            Assert.False(result.IsSuccess);
            Assert.Contains(result.Diagnostics, diagnostic =>
                diagnostic.Code == CompilerDiagnosticCodes.Unsupported
                && diagnostic.Message.Contains("matching", StringComparison.Ordinal));
        }
    }

    [Fact]
    public void IntegerRemainderKeepsNativeOnnxModAndBroadcasts()
    {
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (ModOpTest.Int32_mixed_sign, ModOpTest.Int32_mod_bcast).
        var model = CreateInt32ModModel();
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal("Mod", Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        Assert.Equal([1, -1, 1, 1, 0, 2], ExecuteOnnxInt32(emitted.Value!));
    }

    [Fact]
    public void IntegerRemainderDtypeIntersectionMatchesTorchSharpAndOnnxRuntime()
    {
        AssertIntegerRemainderType("Int8",
            new sbyte[] { -5, 5 }, new sbyte[] { 2, -2 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
            static tensor => tensor.data<sbyte>().ToArray());
        AssertIntegerRemainderType("Int16",
            new short[] { -500, 500 }, new short[] { 200, -200 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int16),
            static tensor => tensor.data<short>().ToArray());
        AssertIntegerRemainderType("Int32",
            new[] { -5, 5 }, new[] { 2, -2 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int32),
            static tensor => tensor.data<int>().ToArray());
        AssertIntegerRemainderType("Int64",
            new long[] { -500, 500 }, new long[] { 200, -200 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int64),
            static tensor => tensor.data<long>().ToArray());
        AssertIntegerRemainderType("UInt8",
            new byte[] { 5, 8 }, new byte[] { 2, 3 },
            static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Byte),
            static tensor => tensor.data<byte>().ToArray());
    }

    [Fact]
    public void PointwiseWhereMappingBroadcastsConditionAndValuesInBothDirections()
    {
        // Torch converter case: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_where).
        // Runtime semantics: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/where_op_test.cc (WhereOpTest.Broadcast).
        var model = CreateWhereModel();
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("Where", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var source = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(source.IsSuccess, FormatDiagnostics(source.Diagnostics));
        Assert.Contains("torch.where(condition, left, right)", source.SourceCode());

        var conditions = new[] { true, false, true, false, true, false };
        var leftValues = new[] { 1f, 2f, 3f, 4f, 5f, 6f };
        var rightValues = new[] { 10f, 20f, 30f };
        var expectedValues = new[] { 1f, 20f, 3f, 10f, 5f, 30f };
        AssertClose(expectedValues, ExecuteWhereModule(source, conditions, leftValues, rightValues));

        const string torchSource = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor condition, global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) { return torch.where(condition, left, right); }";
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithTensorInputs(
            torchSource,
            CompilerTestSource.Boolean("condition"),
            CompilerTestSource.Float32("left"),
            CompilerTestSource.Float32("right")));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations));
        Assert.Equal(operation.Descriptor, torchOperation.Descriptor);
        var emitted = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expectedValues, ExecuteWhereOnnx(emitted.Value!, conditions, leftValues, rightValues));
    }

    [Fact]
    public void PointwiseCastMappingPreservesTargetDtypeInBothDirections()
    {
        // No Cast converter entry exists in third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py; the TorchSharp source uses Tensor.to_type with a static ScalarType.
        // ONNX Runtime case: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/cast_op_test.cc (CastOpTest.NonStringTypes).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>([new OnnxDimension<long>(3)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<long>([new OnnxDimension<long>(3)]));
        model.Graph.AddNode("cast", "Cast", string.Empty, string.Empty, [input], [output],
            [new OnnxAttribute<long>("to", 7L)]);

        var onnxTree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var onnxOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(onnxTree.Value!.Operations));
        Assert.Equal(CompilerOperationCapability.Bidirectional, onnxOperation.Descriptor.Capability);
        var generated = Compiler.GenerateSourceCode(onnxTree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("to_type(torch.ScalarType.Int64)", generated.SourceCode());
        Assert.Equal([1L, -2L, 3L], ExecuteGeneratedCastModule(generated, [1.9f, -2.2f, 3.8f]));

        const string torchSource = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return input.to_type(torch.ScalarType.Int64); }";
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(torchSource));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations));
        Assert.Equal(onnxOperation.Descriptor, torchOperation.Descriptor);
        var emitted = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(7L, Assert.IsType<Onnxify.Cast>(torchOperation.Node).To);
        Assert.Equal([1L, -2L, 3L], ExecuteOnnxCast(emitted.Value!, [1.9f, -2.2f, 3.8f]));
    }

    [Theory]
    [InlineData("Float32", 1L)]
    [InlineData("Byte", 2L)]
    [InlineData("Int8", 3L)]
    [InlineData("Int16", 5L)]
    [InlineData("Int32", 6L)]
    [InlineData("Int64", 7L)]
    [InlineData("Bool", 9L)]
    [InlineData("Float16", 10L)]
    [InlineData("Float64", 11L)]
    [InlineData("BFloat16", 16L)]
    public void CastScalarTypeTargetsRoundTripThroughOnnx(string targetType, long onnxType)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return input.to_type(torch.ScalarType.{targetType}); }}";
        var scanned = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));
        Assert.True(scanned.IsSuccess, FormatDiagnostics(scanned.Diagnostics));
        var emitted = Compiler.GenerateOnnx(scanned.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var emittedNode = Assert.Single(emitted.Value!.Graph.Nodes);
        Assert.Equal("Cast", emittedNode.OpType);
        Assert.Equal(onnxType, Assert.IsType<OnnxAttribute<long>>(Assert.Single(emittedNode.Attributes)).Value);

        var imported = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains($"to_type(torch.ScalarType.{targetType})", generated.SourceCode(), StringComparison.Ordinal);

        var inputValues = new[] { 1f, 2f, 3f };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerTarget = eagerInput.to_type(Enum.Parse<global::TorchSharp.torch.ScalarType>(targetType));
        using var eagerDouble = eagerTarget.to_type(global::TorchSharp.torch.ScalarType.Float64);
        var expected = eagerDouble.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteGeneratedCastAsDouble(generated, inputValues));
        AssertCloseDouble(expected, ExecuteOnnxCastRoundTripAsDouble(onnxType, ClrTypeForCast(targetType), inputValues));
    }

    [Fact]
    public void TorchMultiplyAliasMatchesMulRuntimeAndGeneratedTorchSharp()
    {
        // TorchLib schema alias: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_mul.
        var source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) { return torch.multiply(left, right); }";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal("Mul", Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Contains(emitted.Value!.Graph.Nodes, static node => node.OpType == "Mul");

        var leftValues = new[] { 2f, -3f };
        var rightValues = new[] { 4f, 5f };
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eager = left * right;
        var expected = eager.data<float>().ToArray();
        AssertClose(expected, ExecuteOnnx(emitted.Value, leftValues, [2, 1], rightValues, [1, 2]));
        AssertClose(expected, ExecuteGeneratedBroadcastModule(generated, leftValues, [2, 1], rightValues, [1, 2]));
    }

    [Theory]
    [InlineData("torch.subtract(left, right)", "Sub")]
    [InlineData("torch.divide(left, right)", "Div")]
    [InlineData("torch.true_divide(left, right)", "Div")]
    public void TorchArithmeticAliasesMatchOnnxAndGeneratedRuntime(string expression, string mappingName)
    {
        // TorchLib schemas: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_sub and aten_div aliases.
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return {expression}; }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(tree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var leftValues = new[] { 2f, -3f };
        var rightValues = new[] { 4f, 5f };
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eager = mappingName == "Sub" ? left - right : left / right;
        var expected = eager.data<float>().ToArray();
        AssertClose(expected, ExecuteOnnx(emitted.Value!, leftValues, [2, 1], rightValues, [1, 2]));
        AssertClose(expected, ExecuteGeneratedBroadcastModule(generated, leftValues, [2, 1], rightValues, [1, 2]));
    }

    [Theory]
    [InlineData("input.to_type(dtype)")]
    [InlineData("input.to_type(torch.ScalarType.ComplexFloat32)")]
    [InlineData("input.to_type(torch.ScalarType.UInt8)")]
    [InlineData("input.to_type(torch.ScalarType.UInt16)")]
    [InlineData("input.to_type(torch.ScalarType.UInt32)")]
    [InlineData("input.to_type(torch.ScalarType.UInt64)")]
    [InlineData("input.to_type(torch.ScalarType.Float)")]
    [InlineData("input.to_type(torch.ScalarType.Half)")]
    [InlineData("input.to_type(torch.ScalarType.Double)")]
    [InlineData("input.to_type(torch.ScalarType.SByte)")]
    public void CastRejectsDynamicOrUnsupportedTargetTypes(string castExpression)
    {
        // No Cast converter entry exists in third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py; the compiler supports only statically named TorchSharp ScalarType targets.
        // ONNX Runtime semantics: third_party/onnxruntime/onnxruntime/test/providers/cpu/tensor/cast_op_test.cc (CastOpTest.NonStringTypes).
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, global::TorchSharp.torch.ScalarType dtype) {{ return {castExpression}; }}";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.NotNull(diagnostic.Span);
    }

    [Theory]
    [InlineData(0L)]
    [InlineData(4L)]
    [InlineData(12L)]
    [InlineData(13L)]
    public void CastImportRejectsTargetsMissingFromTorchSharpScalarType(long onnxType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(1) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var output = model.Graph.AddOutput("output", new OnnxTensorType(ClrTypeForCastCode(onnxType), OnnxTensorShape.Create(shape), string.Empty));
        model.Graph.AddNode(new Onnxify.Cast("cast", new Onnxify.CastInputOutputOptions
        {
            Input = new OnnxEdge(input.Name),
            To = onnxType,
            Output = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("not supported by TorchSharp ScalarType", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("torch.exp2(input)", "Exp2", new string[] { "Pow" }, new float[] { -2f, 0f, 3f }, new float[] { 0.25f, 1f, 8f })]
    [InlineData("torch.log1p(input)", "Log1p", new string[] { "Add", "Log" }, new float[] { 0f, 1f, 3f }, new float[] { 0f, 0.6931472f, 1.3862944f })]
    [InlineData("torch.log10(input)", "Log10", new string[] { "Log", "Log", "Div" }, new float[] { 0.1f, 1f, 10f }, new float[] { -1f, 0f, 1f })]
    [InlineData("torch.log2(input)", "Log2", new string[] { "Log", "Log", "Div" }, new float[] { 0.25f, 1f, 8f }, new float[] { -2f, 0f, 3f })]
    [InlineData("torch.erfc(input)", "Erfc", new string[] { "Erf", "Sub" }, new float[] { -1f, 0f, 1f }, new float[] { 1.8427008f, 1f, 0.1572992f })]
    [InlineData("torch.expm1(input)", "Expm1", new string[] { "Exp", "Sub" }, new float[] { -1f, 0f, 1f }, new float[] { -0.63212055f, 0f, 1.7182817f })]
    [InlineData("torch.sinc(input)", "Sinc", new string[] { "Mul", "Sin", "Div", "Equal", "Where" }, new float[] { -1f, 0f, 0.5f, 1f }, new float[] { 0f, 1f, 0.6366198f, 0f })]
    [InlineData("torch.deg2rad(input)", "Deg2Rad", new string[] { "Mul" }, new float[] { -180f, 0f, 90f }, new float[] { -MathF.PI, 0f, MathF.PI / 2f })]
    [InlineData("torch.rad2deg(input)", "Rad2Deg", new string[] { "Mul" }, new float[] { -MathF.PI, 0f, MathF.PI / 2f }, new float[] { -180f, 0f, 90f })]
    [InlineData("torch.rsqrt(input)", "Rsqrt", new string[] { "Sqrt", "Reciprocal" }, new float[] { 0.25f, 1f, 4f }, new float[] { 2f, 1f, 0.5f })]
    [InlineData("torch.frac(input)", "Frac", new string[] { "Abs", "Floor", "Sign", "Mul", "Sub" }, new float[] { -1.5f, -0.25f, 0f, 1.75f }, new float[] { -0.5f, -0.25f, 0f, 0.75f })]
    [InlineData("torch.logit(input)", "Logit", new string[] { "CastLike", "Sub", "Div", "Log" }, new float[] { 0.1f, 0.25f, 0.5f, 0.75f, 0.9f }, new float[] { -2.1972246f, -1.0986123f, 0f, 1.0986123f, 2.1972246f })]
    [InlineData("torch.logit(input, eps: 0.1)", "Logit", new string[] { "CastLike", "CastLike", "LessOrEqual", "Where", "Less", "Where", "CastLike", "Sub", "Div", "Log" }, new float[] { 0f, 0.05f, 0.5f, 0.95f, 1f }, new float[] { -2.1972246f, -2.1972246f, 0f, 2.1972246f, 2.1972246f })]
    public void CompositeUnaryPointwiseMappingsLowerToOnnxAndMatchRuntime(
        string torchExpression,
        string mappingName,
        string[] expectedOperators,
        float[] inputValues,
        float[] expectedValues
    )
    {
        // TorchLib converter cases: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py and special.py (aten_exp2, aten_log1p, aten_log10, aten_log2, aten_deg2rad, aten_rad2deg, aten_rsqrt, aten_frac, aten_special_erfc, aten_special_expm1, aten_special_sinc).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Pow_Float, MathOpTest.Log, MathOpTest.Exp_float, MathOpTest.Abs, MathOpTest.Floor, MathOpTest.Sign, MathOpTest.Mul, MathOpTest.Sub).
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {torchExpression}; }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal(mappingName, operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(tree.Value);

        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expectedOperators, emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        var actualValues = ExecuteOnnxUnary(emitted.Value, inputValues);
        AssertClose(expectedValues, actualValues);

        using var torchInput = global::TorchSharp.torch.tensor(
            inputValues,
            [inputValues.Length],
            dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var torchOutput = mappingName switch
        {
            "Exp2" => global::TorchSharp.torch.exp2(torchInput),
            "Log1p" => global::TorchSharp.torch.log1p(torchInput),
            "Log10" => global::TorchSharp.torch.log10(torchInput),
            "Log2" => global::TorchSharp.torch.log2(torchInput),
            "Erfc" => global::TorchSharp.torch.erfc(torchInput),
            "Expm1" => global::TorchSharp.torch.expm1(torchInput),
            "Sinc" => global::TorchSharp.torch.sinc(torchInput),
            "Deg2Rad" => global::TorchSharp.torch.deg2rad(torchInput),
            "Rad2Deg" => global::TorchSharp.torch.rad2deg(torchInput),
            "Rsqrt" => global::TorchSharp.torch.rsqrt(torchInput),
            "Frac" => global::TorchSharp.torch.frac(torchInput),
            "Logit" when expectedOperators.Length == 3 => global::TorchSharp.torch.logit(torchInput),
            "Logit" => global::TorchSharp.torch.logit(torchInput, eps: 0.1),
            _ => throw new ArgumentOutOfRangeException(nameof(mappingName)),
        };
        AssertClose(torchOutput.data<float>().ToArray(), actualValues);

        AssertClose(actualValues, AssertCompositeRoundTrip(emitted.Value, mappingName, inputValues));
    }

    [Theory]
    [InlineData("torch.exp2(input)", "Exp2", new float[] { -2f, 0f, 3f })]
    [InlineData("torch.deg2rad(input)", "Deg2Rad", new float[] { -180f, 0f, 90f })]
    [InlineData("torch.rad2deg(input)", "Rad2Deg", new float[] { -3.1415927f, 0f, 1.5707964f })]
    public void Float16FloatingCompositeMappingsRoundTrip(string torchExpression, string mappingName, float[] inputValues)
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py (aten_exp2, aten_deg2rad, aten_rad2deg); all use TFloat, including Float16.
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Pow_Float and Mul registrations).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(inputValues.Length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        var constant = model.Graph.AddTensor(
            "constant",
            [],
            [mappingName switch
            {
                "Exp2" => 2f,
                "Deg2Rad" => (float)(Math.PI / 180d),
                "Rad2Deg" => (float)(180d / Math.PI),
                _ => throw new ArgumentOutOfRangeException(nameof(mappingName)),
            }]);
        var typedConstant = new OnnxEdge("typed_constant");
        model.Graph.AddNode(new Onnxify.CastLike("constant_cast", new Onnxify.CastLikeInputOutputOptions
        {
            Input = constant,
            TargetType = new OnnxEdge(input.Name),
            Output = typedConstant,
            Saturate = null,
            RoundMode = null,
        }));
        if (mappingName == "Exp2")
        {
            model.Graph.AddNode(new Onnxify.Pow("exp2", new Onnxify.PowInputOutputOptions
            {
                X = typedConstant,
                Y = new OnnxEdge(input.Name),
                Z = new OnnxEdge(output.Name),
            }));
        }
        else
        {
            model.Graph.AddNode(new Onnxify.Mul($"{mappingName}_mul", new Onnxify.MulInputOutputOptions
            {
                A = new OnnxEdge(input.Name),
                B = typedConstant,
                C = new OnnxEdge(output.Name),
            }));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);

        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        var expectedOperators = mappingName == "Exp2" ? new[] { "CastLike", "Pow" } : ["CastLike", "Mul"];
        Assert.Equal(expectedOperators, reemitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var torchInput = global::TorchSharp.torch.tensor(
            inputValues,
            [inputValues.Length],
            dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var torchOutput = mappingName switch
        {
            "Exp2" => global::TorchSharp.torch.exp2(torchInput),
            "Deg2Rad" => global::TorchSharp.torch.deg2rad(torchInput),
            "Rad2Deg" => global::TorchSharp.torch.rad2deg(torchInput),
            _ => throw new ArgumentOutOfRangeException(nameof(mappingName)),
        };
        var expectedValues = torchOutput.data<Half>().Select(static value => (float)value).ToArray();
        AssertFloat16Close(expectedValues, ExecuteOnnxHalfUnary(model, inputValues));
        AssertFloat16Close(expectedValues, ExecuteOnnxHalfUnary(reemitted.Value, inputValues));
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertFloat16Close(expectedValues, ExecuteGeneratedHalfUnaryModule(generated, inputValues, model));

        var torchSource = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {torchExpression}; }}";
        var torchTree = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(torchSource));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations)).Descriptor.Name);
    }

    [Fact]
    public void Exp2Float64CompositeMatchesTorchSharpAndOnnxRuntime()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>([new OnnxDimension<long>(5)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([new OnnxDimension<long>(5)]));
        var two = model.Graph.AddTensor("two", [], [2d]);
        var typedTwo = new OnnxEdge("typed_two");
        model.Graph.AddNode(new Onnxify.CastLike("cast_two_like_input", new Onnxify.CastLikeInputOutputOptions
        {
            Input = two,
            TargetType = new OnnxEdge(input.Name),
            Output = typedTwo,
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.Pow("exp2", new Onnxify.PowInputOutputOptions
        {
            X = typedTwo,
            Y = new OnnxEdge(input.Name),
            Z = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Exp2", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Pow"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var inputValues = new[] { -10.5d, -2d, 0d, 3d, 20d };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = global::TorchSharp.torch.exp2(eagerInput);
        var expected = eagerOutput.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(emitted.Value, inputValues));
        AssertCloseDouble(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, emitted.Value));

        var torchTree = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(
            "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.exp2(input); }"));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        Assert.Equal("Exp2", Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations)).Descriptor.Name);
    }

    [Theory]
    [InlineData("Float32")]
    [InlineData("Float64")]
    public void RealAngleCompositeMatchesTorchSharpAndOnnxRuntime(string elementTypeName)
    {
        var shape = new OnnxDimension[] { new OnnxDimension<long>(7) };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var tensorType = elementTypeName == "Float32"
            ? OnnxTensorType.Create<float>(shape)
            : OnnxTensorType.Create<double>(shape);
        var input = model.Graph.AddInput("input", tensorType);
        var output = model.Graph.AddOutput("output", tensorType);
        model.Graph.AddNode(new OnnxNode(
            "angle",
            "Angle",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Angle", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Less", "Where", "IsNaN", "Where"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal("Angle", Assert.IsType<CompilerOnnxStep>(Assert.Single(reimported.Value!.Operations)).Descriptor.Name);

        var torchTree = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(
            "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.angle(input); }"));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        Assert.Equal("Angle", Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations)).Descriptor.Name);

        if (elementTypeName == "Float32")
        {
            var inputValues = new[] { float.NegativeInfinity, -1f, -0f, 0f, 1f, float.NaN, float.PositiveInfinity };
            using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
            using var eagerOutput = global::TorchSharp.torch.angle(eagerInput);
            var expected = eagerOutput.data<float>().ToArray();
            AssertSpecialFloatResultsEqual(expected, ExecuteOnnxUnary(emitted.Value, inputValues));
            AssertSpecialFloatResultsEqual(expected, ExecuteGeneratedUnaryModule(generated, inputValues, emitted.Value));
        }
        else
        {
            var inputValues = new[] { double.NegativeInfinity, -1d, -0d, 0d, 1d, double.NaN, double.PositiveInfinity };
            using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
            using var eagerOutput = global::TorchSharp.torch.angle(eagerInput);
            var expected = eagerOutput.data<double>().ToArray();
            AssertSpecialDoubleResultsEqual(expected, ExecuteOnnxDoubleUnary(emitted.Value, inputValues));
            AssertSpecialDoubleResultsEqual(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, emitted.Value));
        }
    }

    [Fact]
    public void RealAngleImporterPreservesTheUpstreamNanInexactPattern()
    {
        var shape = new OnnxDimension[] { new OnnxDimension<long>(3) };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(shape));
        var negative = model.Graph.AddValue("negative", OnnxTensorType.Create<bool>(shape));
        var zero = model.Graph.AddTensor("zero", [], [0f]);
        var pi = model.Graph.AddTensor("pi", [], [MathF.PI]);
        model.Graph.AddNode(new Onnxify.Less("angle_less", new Onnxify.LessInputOutputOptions
        {
            A = new OnnxEdge(input.Name), B = zero, C = negative,
        }));
        model.Graph.AddNode(new Onnxify.Where("angle_where", new Onnxify.WhereInputOutputOptions
        {
            Condition = new OnnxEdge(negative.Name), X = pi, Y = zero, Output = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(["Less", "Where"], imported.Value!.Operations.Cast<CompilerOnnxStep>().Select(static operation => operation.Descriptor.Name));
    }

    [Fact]
    public void RealAngleRejectsFloat16WithoutCpuLessKernel()
    {
        var shape = new OnnxDimension[] { new OnnxDimension<long>(3) };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        model.Graph.AddNode(new OnnxNode(
            "angle",
            "Angle",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
    }

    [Theory]
    [InlineData("Deg2Rad")]
    [InlineData("Rad2Deg")]
    public void AngleConversionFloat64CompositesMatchTorchSharpAndOnnxRuntime(string mappingName)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>([new OnnxDimension<long>(5)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([new OnnxDimension<long>(5)]));
        model.Graph.AddNode(new OnnxNode(
            mappingName.ToLowerInvariant(),
            mappingName,
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(input.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var inputValues = mappingName == "Deg2Rad"
            ? new[] { -180d, -45d, 0d, 90d, 360d }
            : new[] { -Math.PI, -Math.PI / 4d, 0d, Math.PI / 2d, 2d * Math.PI };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = mappingName == "Deg2Rad"
            ? global::TorchSharp.torch.deg2rad(eagerInput)
            : global::TorchSharp.torch.rad2deg(eagerInput);
        var expected = eagerOutput.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteOnnxDoubleUnary(emitted.Value!, inputValues));
        AssertCloseDouble(expected, ExecuteGeneratedDoubleUnaryModule(generated, inputValues, emitted.Value!));
    }

    [Fact]
    public void ErfFloat16ImportsExportsAndExecutesAcrossCompilerPaths()
    {
        // ONNX Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Erf Float16 registration).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(5) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        model.Graph.AddNode(new Onnxify.Erf("erf", new Onnxify.ErfInputOutputOptions
        {
            Input = new OnnxEdge(input.Name),
            Output = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Erf", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var inputValues = new[] { -3f, -0.5f, 0f, 0.5f, 3f };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.erf(eagerInput);
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        AssertFloat16Close(expected, ExecuteOnnxHalfUnary(emitted.Value!, inputValues));
        AssertFloat16Close(expected, ExecuteGeneratedHalfUnaryModule(generated, inputValues, emitted.Value!));

        var torchTree = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(
            "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return torch.erf(input); }"));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        Assert.Equal("Erf", Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations)).Descriptor.Name);
    }

    [Fact]
    public void ErfcRejectsFloat64BecauseCpuErfKernelIsUnavailable()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(3) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        var erf = model.Graph.AddValue("erf", OnnxTensorType.Create<double>(shape));
        var one = model.Graph.AddTensor("one", [], [1d]);
        model.Graph.AddNode(new Onnxify.Erf("erf", new Onnxify.ErfInputOutputOptions
        {
            Input = new OnnxEdge(input.Name),
            Output = erf,
        }));
        model.Graph.AddNode(new Onnxify.Sub("erfc", new Onnxify.SubInputOutputOptions
        {
            A = new OnnxEdge(one.Name),
            B = new OnnxEdge(erf.Name),
            C = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
    }

    [Fact]
    public void ErfcFloat16ImportsEmitsAndRoundTripsCastLikePattern()
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/special.py::aten_special_erfc (TFloat includes Float16).
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Erf Float16 registration; Sub Float16 registration).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(3) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        var one = model.Graph.AddTensor("one", [], [1f]);
        var typedOne = new OnnxEdge("typed_one");
        var erf = model.Graph.AddValue("erf", OnnxTensorType.Create<Half>(shape));
        model.Graph.AddNode(new Onnxify.CastLike("one_cast", new Onnxify.CastLikeInputOutputOptions
        {
            Input = one,
            TargetType = new OnnxEdge(input.Name),
            Output = typedOne,
            Saturate = null,
            RoundMode = null,
        }));
        model.Graph.AddNode(new Onnxify.Erf("erf", new Onnxify.ErfInputOutputOptions
        {
            Input = new OnnxEdge(input.Name),
            Output = erf,
        }));
        model.Graph.AddNode(new Onnxify.Sub("erfc", new Onnxify.SubInputOutputOptions
        {
            A = typedOne,
            B = new OnnxEdge(erf.Name),
            C = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Erfc", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Erf", "CastLike", "Sub"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var inputValues = new[] { -1f, 0f, 1f };
        using var torchInput = global::TorchSharp.torch.tensor(inputValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var torchOutput = global::TorchSharp.torch.erfc(torchInput);
        var expected = torchOutput.data<Half>().Select(static value => (float)value).ToArray();
        AssertFloat16Close(expected, ExecuteOnnxHalfUnary(model, inputValues));
        AssertFloat16Close(expected, ExecuteOnnxHalfUnary(emitted.Value, inputValues));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertFloat16Close(expected, ExecuteGeneratedHalfUnaryModule(generated, inputValues, model));
        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal("Erfc", Assert.IsType<CompilerOnnxStep>(Assert.Single(reimported.Value!.Operations)).Descriptor.Name);
    }

    [Fact]
    public void LogitRejectsDynamicEpsilon()
    {
        var source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, double eps) { return torch.logit(input, eps: eps); }";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.NotNull(diagnostic.Span);
    }

    [Theory]
    [InlineData("torch.div(left, right, roundingMode: \"trunc\")")]
    [InlineData("torch.div(left, right, roundingMode: \"floor\")")]
    public void DivModeWithRuntimeDtypeDependentRoundingIsRejected(string call)
    {
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return {call}; }}";
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));
        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.NotNull(diagnostic.Span);
    }

    [Fact]
    public void FloorDivideImportsFloatDivisionAndFloorAndReemitsOnnx()
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_floor_divide (floating branch).
        // ONNX Runtime: math/element_wise_ops_test.cc (Div and Floor).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<float>(shape));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<float>(shape));
        var quotient = model.Graph.AddValue("quotient", OnnxTensorType.Create<float>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(shape));
        model.Graph.AddNode(new Onnxify.Div("floor_divide_div", new Onnxify.DivInputOutputOptions
        {
            A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = quotient,
        }));
        model.Graph.AddNode(new Onnxify.Floor("floor_divide_floor", new Onnxify.FloorInputOutputOptions
        {
            X = new OnnxEdge(quotient.Name), Y = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("FloorDivide", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("torch.floor_divide", generated.SourceCode(), StringComparison.Ordinal);

        var leftValues = new[] { -7f, 7f, -7.5f, 7.5f };
        var rightValues = new[] { 3f, -3f, 3f, -3f };
        var expected = new[] { -3f, -3f, -3f, -3f };
        AssertClose(expected, ExecuteOnnx(model, leftValues, [4], rightValues, [4]));
        AssertClose(expected, ExecuteGeneratedComposite(generated, [leftValues, rightValues], model));
        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal(["Div", "Floor"], reemitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        AssertClose(expected, ExecuteOnnx(reemitted.Value, leftValues, [4], rightValues, [4]));
    }

    [Fact]
    public void FloorDivideImportsSignedIntegerCorrectionPattern()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(4) };
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>(shape));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>(shape));
        OnnxEdge Value(string name)
        {
            model.Graph.AddValue(name, OnnxTensorType.Create<int>(shape));
            return new OnnxEdge(name);
        }

        OnnxEdge BoolValue(string name)
        {
            model.Graph.AddValue(name, OnnxTensorType.Create<bool>(shape));
            return new OnnxEdge(name);
        }
        var signLeft = Value("sign_left");
        var signRight = Value("sign_right");
        var equalSigns = BoolValue("equal_signs");
        var differentSigns = BoolValue("different_signs");
        var remainder = Value("remainder");
        var remainderNonZero = BoolValue("remainder_nonzero");
        var correctionCondition = BoolValue("correction_condition");
        var correction = Value("correction");
        var quotient = Value("quotient");

        model.Graph.AddNode(new Onnxify.Sign("sign_left_node", new Onnxify.SignInputOutputOptions { Input = new OnnxEdge(left.Name), Output = signLeft }));
        model.Graph.AddNode(new Onnxify.Sign("sign_right_node", new Onnxify.SignInputOutputOptions { Input = new OnnxEdge(right.Name), Output = signRight }));
        model.Graph.AddNode(new Onnxify.Equal("equal_signs_node", new Onnxify.EqualInputOutputOptions { A = signLeft, B = signRight, C = equalSigns }));
        model.Graph.AddNode(new Onnxify.Not("different_signs_node", new Onnxify.NotInputOutputOptions { X = equalSigns, Y = differentSigns }));
        model.Graph.AddNode(new Onnxify.Mod("remainder_node", new Onnxify.ModInputOutputOptions { A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = remainder }));
        model.Graph.AddNode(new Onnxify.Cast("remainder_nonzero_node", new Onnxify.CastInputOutputOptions { Input = remainder, To = 9, Output = remainderNonZero }));
        model.Graph.AddNode(new Onnxify.And("correction_condition_node", new Onnxify.AndInputOutputOptions { A = differentSigns, B = remainderNonZero, C = correctionCondition }));
        model.Graph.AddNode(new Onnxify.Cast("correction_node", new Onnxify.CastInputOutputOptions { Input = correctionCondition, To = 6, Output = correction }));
        model.Graph.AddNode(new Onnxify.Div("quotient_node", new Onnxify.DivInputOutputOptions { A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = quotient }));
        model.Graph.AddNode(new Onnxify.Sub("floor_divide_node", new Onnxify.SubInputOutputOptions { A = quotient, B = correction, C = new OnnxEdge(output.Name) }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("FloorDivide", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("torch.floor_divide", generated.SourceCode(), StringComparison.Ordinal);

        var leftValues = new[] { -7, 7, -6, 6 };
        var rightValues = new[] { 3, -3, 3, -3 };
        var expected = new[] { -3, -3, -2, -2 };
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-floor-divide-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var outputs = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<int>(leftValues, [4])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<int>(rightValues, [4])),
            ]);
            Assert.Equal(expected, outputs.Single().AsTensor<int>().ToArray());
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }

        using var torchLeft = global::TorchSharp.torch.tensor(leftValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var torchRight = global::TorchSharp.torch.tensor(rightValues, [4L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var torchExpected = global::TorchSharp.torch.floor_divide(torchLeft, torchRight);
        Assert.Equal(torchExpected.data<int>().ToArray(), expected);

        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal(10, reemitted.Value!.Graph.Nodes.Count);
        Assert.Equal(expected, ExecuteOnnxElementwise(reemitted.Value, leftValues, rightValues));
    }

    [Fact]
    public void FloorDivideImportsUnsignedDivisionAsFloorDivision()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(3) };
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<uint>(shape));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<uint>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<uint>(shape));
        model.Graph.AddNode(new Onnxify.Div("unsigned_floor_divide", new Onnxify.DivInputOutputOptions
        {
            A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("FloorDivide", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var reemitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal("Div", Assert.Single(reemitted.Value!.Graph.Nodes).OpType);
    }

    [Theory]
    [InlineData("BitwiseAnd", "And", "Boolean")]
    [InlineData("BitwiseOr", "Or", "Boolean")]
    [InlineData("BitwiseXor", "Xor", "Boolean")]
    [InlineData("BitwiseNot", "Not", "Boolean")]
    [InlineData("BitwiseAnd", "BitwiseAnd", "Int32")]
    [InlineData("BitwiseOr", "BitwiseOr", "Int32")]
    [InlineData("BitwiseXor", "BitwiseXor", "Int32")]
    [InlineData("BitwiseNot", "BitwiseNot", "Int32")]
    public void TypedTorchSharpBitwiseSourceSelectsLogicalOrIntegerOnnx(
        string methodName,
        string expectedOperator,
        string elementTypeName)
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py bitwise converters.
        // ONNX Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc.
        var elementType = elementTypeName switch
        {
            "Boolean" => CompilerElementType.Boolean,
            "Int32" => CompilerElementType.Int32,
            _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName)),
        };
        var tree = Compiler.CreateTreeFromTorchSharp(CreateTypedSource(methodName, elementType));
        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal(expectedOperator, operation.Node.OpType);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expectedOperator, Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        if (elementType == CompilerElementType.Boolean)
        {
            var input = new[] { true, false, true, false };
            var right = new[] { true, true, false, false };
            var expected = methodName switch
            {
                "BitwiseAnd" => new[] { true, false, false, false },
                "BitwiseOr" => new[] { true, true, true, false },
                "BitwiseXor" => new[] { false, true, true, false },
                _ => new[] { false, true, false, true },
            };
            Assert.Equal(expected, ExecuteOnnxElementwise(emitted.Value, input, methodName == "BitwiseNot" ? null : right));
        }
        else
        {
            var input = new[] { 10, 12, 7, 5 };
            var right = new[] { 6, 5, 3, 2 };
            var expected = methodName switch
            {
                "BitwiseAnd" => new[] { 2, 4, 3, 0 },
                "BitwiseOr" => new[] { 14, 13, 7, 7 },
                "BitwiseXor" => new[] { 12, 9, 4, 7 },
                _ => new[] { -11, -13, -8, -6 },
            };
            Assert.Equal(expected, ExecuteOnnxElementwise(emitted.Value, input, methodName == "BitwiseNot" ? null : right));
        }
    }

    [Fact]
    public void CSharpExplicitTensorCastTypeFlowsThroughLocalAliasAndControlsOnnxOutput()
    {
        var tree = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(
            """
            public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
            {
                var typed = input.to_type(torch.ScalarType.Int64);
                var alias = typed;
                return alias;
            }
            """));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var computation = tree.Value!;
        Assert.Equal(CompilerElementType.Int64,
            Assert.IsType<CompilerTensorType>(computation.IntermediateValues.Single(value => value.Name == "typed").Type).ElementType);
        Assert.Equal(CompilerElementType.Int64,
            Assert.IsType<CompilerTensorType>(computation.IntermediateValues.Single(value => value.Name == "alias").Type).ElementType);
        Assert.Equal(CompilerElementType.Int64,
            Assert.IsType<CompilerTensorType>(Assert.Single(computation.Outputs).Type).ElementType);

        var emitted = Compiler.GenerateOnnx(computation);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var cast = Assert.IsType<Onnxify.Cast>(emitted.Value!.Graph.Nodes[0]);
        var alias = Assert.Single(emitted.Value.Graph.Nodes.Skip(1));
        Assert.Equal("Identity", alias.OpType);
        Assert.Equal(7, cast.To);
    }

    [Theory]
    [InlineData("FloorDivideFloat32", "Float32", "Div,Floor")]
    [InlineData("FloorDivideFloat64", "Float64", "Div,Floor")]
    [InlineData("FloorDivideInt32", "Int32", "Sign,Sign,Equal,Not,Mod,Cast,And,Cast,Div,Sub")]
    [InlineData("FloorDivideUInt32", "UInt32", "Div")]
    public void TypedTorchSharpFloorDivideSourceEmitsAndReimportsDtypeSpecificOnnx(
        string methodName,
        string elementTypeName,
        string expectedOperatorsCsv)
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_floor_divide.
        // ONNX Runtime: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops_test.cc (Div and Floor).
        var elementType = elementTypeName switch
        {
            "Float32" => CompilerElementType.Float32,
            "Float64" => CompilerElementType.Float64,
            "Int32" => CompilerElementType.Int32,
            "UInt32" => CompilerElementType.UInt32,
            _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName)),
        };
        var tree = Compiler.CreateTreeFromTorchSharp(CreateTypedSource(methodName, elementType));
        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal("FloorDivide", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(tree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expectedOperatorsCsv.Split(','), emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal("FloorDivide", Assert.Single(reimported.Value!.Operations.OfType<CompilerOnnxStep>()).Descriptor.Name);
        var reemitted = Compiler.GenerateOnnx(reimported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        Assert.Equal(expectedOperatorsCsv.Split(','), reemitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        if (elementType == CompilerElementType.Float32)
        {
            var left = new[] { -7f, 7f, -7.5f, 7.5f };
            var right = new[] { 3f, -3f, 3f, -3f };
            AssertClose(new[] { -3f, -3f, -3f, -3f }, ExecuteOnnxElementwise(emitted.Value, left, right));
        }
        else if (elementType == CompilerElementType.Int32)
        {
            var left = new[] { -7, 7, -6, 6 };
            var right = new[] { 3, -3, 3, -3 };
            Assert.Equal(new[] { -3, -3, -2, -2 }, ExecuteOnnxElementwise(emitted.Value, left, right));
        }
    }

    [Fact]
    public void DtypeDependentSourceOperatorRejectsUnknownInputTypes()
    {
        var source = new CSharpTorchSharpSource(
            "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => torch.floor_divide(left, right);");
        var tree = Compiler.CreateTreeFromTorchSharp(source);

        Assert.False(tree.IsSuccess);
        Assert.Contains(tree.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("statically known tensor element types", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("torch.logaddexp(left, right)", "LogAddExp", new string[] { "Sub", "Abs", "Neg", "Exp", "Add", "Log", "Max", "Add", "IsInf", "IsInf", "Equal", "And", "And", "Where" })]
    [InlineData("torch.logaddexp2(left, right)", "LogAddExp2", new string[] { "Sub", "Abs", "Neg", "Pow", "Add", "Log", "Log", "Div", "Max", "Add", "IsInf", "IsInf", "Equal", "And", "And", "Where" })]
    [InlineData("torch.heaviside(left, right)", "Heaviside", new string[] { "CastLike", "CastLike", "Less", "Where", "Equal", "Where" })]
    [InlineData("torch.xlogy(left, right)", "XLogY", new string[] { "CastLike", "IsNaN", "Equal", "Log", "Mul", "Where", "Where" })]
    public void CompositeBinaryPointwiseMappingsLowerToOnnxAndMatchRuntime(
        string torchExpression,
        string mappingName,
        string[] expectedOperators
    )
    {
        // TorchLib converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops/core.py (aten_logaddexp, aten_logaddexp2) and ops/special.py (aten_special_xlogy).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Exp_float, MathOpTest.Log, MathOpTest.Pow_Float, MathOpTest.Add_float).
        var leftValues = mappingName switch
        {
            "XLogY" => new[] { -2f, 0f, 100f, 1f, -1f },
            _ => new[] { -2f, 0f, 100f, float.PositiveInfinity, float.NegativeInfinity },
        };
        var rightValues = mappingName switch
        {
            "Heaviside" => new[] { 2f, 3f, 100f, float.PositiveInfinity, float.NegativeInfinity },
            "XLogY" => new[] { 2f, float.NaN, 100f, 3f, 4f },
            _ => new[] { 2f, 1f, 100f, float.PositiveInfinity, float.NegativeInfinity },
        };
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return {torchExpression}; }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal(mappingName, operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(tree.Value);

        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expectedOperators, emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var left = global::TorchSharp.torch.tensor(leftValues, [leftValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [rightValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var torchOutput = mappingName switch
        {
            "LogAddExp" => global::TorchSharp.torch.logaddexp(left, right),
            "LogAddExp2" => global::TorchSharp.torch.logaddexp2(left, right),
            "Heaviside" => global::TorchSharp.torch.heaviside(left, right),
            "XLogY" => global::TorchSharp.torch.xlogy(left, right),
            _ => throw new ArgumentOutOfRangeException(nameof(mappingName)),
        };
        AssertClose(torchOutput.data<float>().ToArray(), ExecuteOnnx(emitted.Value, leftValues, [5], rightValues, [5]));

        var onnxValues = ExecuteOnnx(emitted.Value, leftValues, [5], rightValues, [5]);
        AssertClose(onnxValues, AssertCompositeRoundTrip(emitted.Value, mappingName, leftValues, rightValues));
    }

    [Fact]
    public void HeavisideFloat16UsesInputTypedConstantsAndMatchesTorchSharpAndOnnxRuntime()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<Half>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<Half>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([2, 2]));
        model.Graph.AddNode(new OnnxNode(
            "heaviside",
            "Heaviside",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(left.Name), new OnnxEdge(right.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "CastLike", "Less", "Where", "Equal", "Where"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var leftValues = new[] { (Half)(-1f), (Half)0f };
        var rightValues = new[] { (Half)0f, (Half)1f };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues.Select(static value => (float)value).ToArray(), [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues.Select(static value => (float)value).ToArray(), [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.heaviside(eagerLeft, eagerRight);
        var expected = eagerOutput.data<Half>().ToArray();
        var actual = ExecuteOnnxHalfBroadcast(
            emitted.Value,
            leftValues.Select(static value => (float)value).ToArray(),
            rightValues.Select(static value => (float)value).ToArray());
        AssertClose(expected.Select(static value => (float)value).ToArray(), actual);

        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("Heaviside", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(roundTrip.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var generatedOutput = ExecuteGeneratedGenericBinaryModule(
            generated,
            leftValues,
            rightValues,
            static (values, shape) => global::TorchSharp.torch.tensor(values.Select(static value => (float)value).ToArray(), shape, dtype: global::TorchSharp.torch.ScalarType.Float16),
            static tensor => tensor.data<Half>().ToArray(),
            emitted.Value);
        Assert.Equal(expected, generatedOutput);
    }

    [Fact]
    public void XLogYFloat16UsesInputTypedZeroAndMatchesTorchSharpAndOnnxRuntime()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<Half>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<Half>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>([2, 2]));
        model.Graph.AddNode(new OnnxNode(
            "xlogy",
            "XLogY",
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(left.Name), new OnnxEdge(right.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["CastLike", "IsNaN", "Equal", "Log", "Mul", "Where", "Where"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        var leftValues = new[] { (Half)(-2f), (Half)0f };
        var rightValues = new[] { (Half)2f, Half.NaN };
        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues.Select(static value => (float)value).ToArray(), [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues.Select(static value => (float)value).ToArray(), [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = global::TorchSharp.torch.xlogy(eagerLeft, eagerRight);
        var expected = eagerOutput.data<Half>().Select(static value => (float)value).ToArray();
        var actual = ExecuteOnnxHalfBroadcast(
            emitted.Value,
            leftValues.Select(static value => (float)value).ToArray(),
            rightValues.Select(static value => (float)value).ToArray());
        AssertClose(expected, actual);
        Assert.True(float.IsNaN(expected[^1]));

        var roundTrip = Compiler.CreateTreeFromOnnx(emitted.Value);
        Assert.True(roundTrip.IsSuccess, FormatDiagnostics(roundTrip.Diagnostics));
        Assert.Equal("XLogY", Assert.IsType<CompilerOnnxStep>(Assert.Single(roundTrip.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(roundTrip.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var generatedOutput = ExecuteGeneratedGenericBinaryModule(
            generated,
            leftValues,
            rightValues,
            static (values, shape) => global::TorchSharp.torch.tensor(values.Select(static value => (float)value).ToArray(), shape, dtype: global::TorchSharp.torch.ScalarType.Float16),
            static tensor => tensor.data<Half>().ToArray(),
            emitted.Value);
        AssertClose(expected, generatedOutput.Select(static value => (float)value).ToArray());
    }

    [Theory]
    [InlineData("torch.addcdiv(input, first, second)", "AddCdiv", new string[] { "Div", "Mul", "Add" })]
    [InlineData("torch.addcmul(input, first, second)", "AddCmul", new string[] { "Mul", "Mul", "Add" })]
    [InlineData("torch.addcdiv(input, first, second, value: 1f)", "AddCdiv", new string[] { "Div", "Mul", "Add" })]
    [InlineData("torch.addcmul(input, first, second, value: 1f)", "AddCmul", new string[] { "Mul", "Mul", "Add" })]
    [InlineData("torch.addcdiv(input, first, second, value: 0.5f)", "AddCdiv", new string[] { "Div", "Mul", "Add" })]
    [InlineData("torch.addcmul(input, first, second, value: 0.5f)", "AddCmul", new string[] { "Mul", "Mul", "Add" })]
    public void CompositeTernaryPointwiseMappingsSupportStaticScale(
        string torchExpression,
        string mappingName,
        string[] expectedOperators
    )
    {
        // TorchLib converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops/core.py (aten_addcdiv, aten_addcmul).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Div_float, MathOpTest.Mul_float, MathOpTest.Add_float).
        var inputValues = new[] { 1f, 2f, 3f };
        var firstValues = new[] { 2f, 4f, 6f };
        var secondValues = new[] { 1f, 2f, 3f };
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, global::TorchSharp.torch.Tensor first, global::TorchSharp.torch.Tensor second) {{ return {torchExpression}; }}";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal(mappingName, operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(tree.Value);

        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expectedOperators, emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var input = global::TorchSharp.torch.tensor(inputValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var first = global::TorchSharp.torch.tensor(firstValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var second = global::TorchSharp.torch.tensor(secondValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = mappingName == "AddCdiv"
            ? torchExpression.Contains("0.5f", StringComparison.Ordinal)
                ? global::TorchSharp.torch.addcdiv(input, first, second, value: 0.5)
                : global::TorchSharp.torch.addcdiv(input, first, second, value: 1.0)
            : torchExpression.Contains("0.5f", StringComparison.Ordinal)
                ? global::TorchSharp.torch.addcmul(input, first, second, value: 0.5)
                : global::TorchSharp.torch.addcmul(input, first, second, value: 1.0);
        AssertClose(eagerOutput.data<float>().ToArray(), ExecuteOnnxThreeInputs(
            emitted.Value,
            ["input", "first", "second"],
            [inputValues, firstValues, secondValues]));
        AssertClose(eagerOutput.data<float>().ToArray(), AssertCompositeRoundTrip(
            emitted.Value,
            mappingName,
            inputValues,
            firstValues,
            secondValues));
    }

    [Theory]
    [InlineData("AddCdiv")]
    [InlineData("AddCmul")]
    public void TernaryArithmeticCompositesSupportFloat64RoundTrip(string mappingName)
    {
        const double scale = 0.125d;
        var inputValues = new[] { 1d, -2d, 3d };
        var firstValues = new[] { 2d, 4d, -6d };
        var secondValues = new[] { 1d, -2d, 3d };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var start = model.Graph.AddInput("start", OnnxTensorType.Create<double>([new OnnxDimension<long>(3)]));
        var end = model.Graph.AddInput("end", OnnxTensorType.Create<double>([new OnnxDimension<long>(3)]));
        var weight = model.Graph.AddInput("weight", OnnxTensorType.Create<double>([new OnnxDimension<long>(3)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([new OnnxDimension<long>(3)]));
        var scaleValue = model.Graph.AddTensor("scale", [], [scale]);
        model.Graph.AddNode(new OnnxNode(
            mappingName.ToLowerInvariant(),
            mappingName,
            "com.onnxify.compiler",
            string.Empty,
            [new OnnxEdge(start.Name), new OnnxEdge(end.Name), new OnnxEdge(weight.Name), new OnnxEdge(scaleValue.Name)],
            [new OnnxEdge(output.Name)],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var input = global::TorchSharp.torch.tensor(inputValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var first = global::TorchSharp.torch.tensor(firstValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var second = global::TorchSharp.torch.tensor(secondValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var expectedTensor = mappingName == "AddCdiv"
            ? global::TorchSharp.torch.addcdiv(input, first, second, value: scale)
            : global::TorchSharp.torch.addcmul(input, first, second, value: scale);
        var expected = expectedTensor.data<double>().ToArray();
        AssertCloseDouble(expected, ExecuteOnnxDoubleThreeInputs(emitted.Value!, inputValues, firstValues, secondValues));
        AssertCloseDouble(expected, ExecuteGeneratedDoubleThreeInputsModule(generated, emitted.Value!, inputValues, firstValues, secondValues));

        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(reimported.Value!.Operations)).Descriptor.Name);
        var reemitted = Compiler.GenerateOnnx(reimported.Value);
        Assert.True(reemitted.IsSuccess, FormatDiagnostics(reemitted.Diagnostics));
        AssertCloseDouble(expected, ExecuteOnnxDoubleThreeInputs(reemitted.Value!, inputValues, firstValues, secondValues));
    }

    [Theory]
    [InlineData("AddCdiv")]
    [InlineData("AddCmul")]
    public void TernaryArithmeticCompositesSupportFloat16RoundTrip(string mappingName)
    {
        // TorchLib: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_addcdiv, aten_addcmul; Float16 cases).
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Float16 Div, Mul, and Add kernels).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(2) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<Half>(shape));
        var first = model.Graph.AddInput("first", OnnxTensorType.Create<Half>(shape));
        var second = model.Graph.AddInput("second", OnnxTensorType.Create<Half>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<Half>(shape));
        var value = model.Graph.AddTensor("value", [], [(Half)0.5f]);

        if (mappingName == "AddCdiv")
        {
            var quotient = model.Graph.AddValue("quotient", OnnxTensorType.Create<Half>(shape));
            var scaled = model.Graph.AddValue("scaled", OnnxTensorType.Create<Half>(shape));
            model.Graph.AddNode(new Onnxify.Div("divide", new Onnxify.DivInputOutputOptions
            {
                A = new OnnxEdge(first.Name), B = new OnnxEdge(second.Name), C = quotient,
            }));
            model.Graph.AddNode(new Onnxify.Mul("scale", new Onnxify.MulInputOutputOptions
            {
                A = new OnnxEdge(quotient.Name), B = value, C = scaled,
            }));
            model.Graph.AddNode(new Onnxify.Add("addcdiv", new Onnxify.AddInputOutputOptions
            {
                A = new OnnxEdge(input.Name), B = new OnnxEdge(scaled.Name), C = new OnnxEdge(output.Name),
            }));
        }
        else
        {
            var product = model.Graph.AddValue("product", OnnxTensorType.Create<Half>(shape));
            var scaled = model.Graph.AddValue("scaled", OnnxTensorType.Create<Half>(shape));
            model.Graph.AddNode(new Onnxify.Mul("scale", new Onnxify.MulInputOutputOptions
            {
                A = value, B = new OnnxEdge(first.Name), C = product,
            }));
            model.Graph.AddNode(new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions
            {
                A = new OnnxEdge(product.Name), B = new OnnxEdge(second.Name), C = scaled,
            }));
            model.Graph.AddNode(new Onnxify.Add("addcmul", new Onnxify.AddInputOutputOptions
            {
                A = new OnnxEdge(input.Name), B = new OnnxEdge(scaled.Name), C = new OnnxEdge(output.Name),
            }));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var inputValues = new[] { 1f, 2f };
        var firstValues = new[] { 2f, 4f };
        var secondValues = new[] { 2f, 2f };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerFirst = global::TorchSharp.torch.tensor(firstValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerSecond = global::TorchSharp.torch.tensor(secondValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var eagerOutput = mappingName == "AddCdiv"
            ? global::TorchSharp.torch.addcdiv(eagerInput, eagerFirst, eagerSecond, value: 0.5)
            : global::TorchSharp.torch.addcmul(eagerInput, eagerFirst, eagerSecond, value: 0.5);
        var expected = eagerOutput.data<Half>().Select(static item => (float)item).ToArray();
        AssertFloat16Close(expected, ExecuteOnnxHalfThreeInputs(model, inputValues, firstValues, secondValues));
        AssertFloat16Close(expected, ExecuteOnnxHalfThreeInputs(emitted.Value!, inputValues, firstValues, secondValues));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertFloat16Close(expected, ExecuteGeneratedHalfThreeInputs(generated, inputValues, firstValues, secondValues, model));

        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal(mappingName, Assert.IsType<CompilerOnnxStep>(Assert.Single(reimported.Value!.Operations)).Descriptor.Name);
    }

    [Fact]
    public void AddCmulSupportsInt32Tensors()
    {
        // TorchLib: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_addcmul uses TReal and tests Int32).
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Mul_int32 and Add_int32).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(2) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<int>(shape));
        var first = model.Graph.AddInput("first", OnnxTensorType.Create<int>(shape));
        var second = model.Graph.AddInput("second", OnnxTensorType.Create<int>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>(shape));
        var value = model.Graph.AddTensor("value", [], [1]);
        var product = model.Graph.AddValue("product", OnnxTensorType.Create<int>(shape));
        var scaled = model.Graph.AddValue("scaled", OnnxTensorType.Create<int>(shape));
        model.Graph.AddNode(new Onnxify.Mul("scale", new Onnxify.MulInputOutputOptions
        {
            A = value, B = new OnnxEdge(first.Name), C = product,
        }));
        model.Graph.AddNode(new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions
        {
            A = new OnnxEdge(product.Name), B = new OnnxEdge(second.Name), C = scaled,
        }));
        model.Graph.AddNode(new Onnxify.Add("addcmul", new Onnxify.AddInputOutputOptions
        {
            A = new OnnxEdge(input.Name), B = new OnnxEdge(scaled.Name), C = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("AddCmul", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var inputValues = new[] { 1, 2 };
        var firstValues = new[] { 2, 4 };
        var secondValues = new[] { 3, 2 };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerFirst = global::TorchSharp.torch.tensor(firstValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerSecond = global::TorchSharp.torch.tensor(secondValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerOutput = global::TorchSharp.torch.addcmul(eagerInput, eagerFirst, eagerSecond, value: 1.0);
        var expected = eagerOutput.data<int>().ToArray();
        Assert.Equal(expected, ExecuteOnnxInt32ThreeInputs(model, inputValues, firstValues, secondValues));
        Assert.Equal(expected, ExecuteOnnxInt32ThreeInputs(emitted.Value!, inputValues, firstValues, secondValues));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt32ThreeInputs(generated, inputValues, firstValues, secondValues, model));

        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal("AddCmul", Assert.IsType<CompilerOnnxStep>(Assert.Single(reimported.Value!.Operations)).Descriptor.Name);
    }

    [Fact]
    public void AddCmulSupportsInt64Tensors()
    {
        // TorchLib: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (aten_addcmul uses TReal; ops_test.py includes Int64).
        // Runtime: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (Mul_int64 and Add_int64).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(2) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<long>(shape));
        var first = model.Graph.AddInput("first", OnnxTensorType.Create<long>(shape));
        var second = model.Graph.AddInput("second", OnnxTensorType.Create<long>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<long>(shape));
        var value = model.Graph.AddTensor("value", [], [1L]);
        var product = model.Graph.AddValue("product", OnnxTensorType.Create<long>(shape));
        var scaled = model.Graph.AddValue("scaled", OnnxTensorType.Create<long>(shape));
        model.Graph.AddNode(new Onnxify.Mul("scale", new Onnxify.MulInputOutputOptions
        {
            A = value, B = new OnnxEdge(first.Name), C = product,
        }));
        model.Graph.AddNode(new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions
        {
            A = new OnnxEdge(product.Name), B = new OnnxEdge(second.Name), C = scaled,
        }));
        model.Graph.AddNode(new Onnxify.Add("addcmul", new Onnxify.AddInputOutputOptions
        {
            A = new OnnxEdge(input.Name), B = new OnnxEdge(scaled.Name), C = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("AddCmul", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        var inputValues = new[] { 1L, 2L };
        var firstValues = new[] { 2L, 4L };
        var secondValues = new[] { 3L, 2L };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerFirst = global::TorchSharp.torch.tensor(firstValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerSecond = global::TorchSharp.torch.tensor(secondValues, [2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerOutput = global::TorchSharp.torch.addcmul(eagerInput, eagerFirst, eagerSecond, value: 1.0);
        var expected = eagerOutput.data<long>().ToArray();
        Assert.Equal(expected, ExecuteOnnxInt64ThreeInputs(model, inputValues, firstValues, secondValues));
        Assert.Equal(expected, ExecuteOnnxInt64ThreeInputs(emitted.Value!, inputValues, firstValues, secondValues));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt64ThreeInputs(generated, inputValues, firstValues, secondValues, model));

        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal("AddCmul", Assert.IsType<CompilerOnnxStep>(Assert.Single(reimported.Value!.Operations)).Descriptor.Name);
    }

    private static void AssertAddCmulIntegerType<T>(
        T[] inputValues,
        T[] firstValues,
        T[] secondValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTorchTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTorchTensor)
        where T : unmanaged
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(inputValues.Length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<T>(shape));
        var first = model.Graph.AddInput("first", OnnxTensorType.Create<T>(shape));
        var second = model.Graph.AddInput("second", OnnxTensorType.Create<T>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<T>(shape));
        var scalar = model.Graph.AddTensor("scale_value", [], [(T)Convert.ChangeType(1, typeof(T), System.Globalization.CultureInfo.InvariantCulture)]);
        var product = model.Graph.AddValue("scaled_first", OnnxTensorType.Create<T>(shape));
        var scaled = model.Graph.AddValue("scaled_product", OnnxTensorType.Create<T>(shape));
        model.Graph.AddNode(new Onnxify.Mul("scale", new Onnxify.MulInputOutputOptions
        {
            A = scalar, B = new OnnxEdge(first.Name), C = product,
        }));
        model.Graph.AddNode(new Onnxify.Mul("multiply", new Onnxify.MulInputOutputOptions
        {
            A = new OnnxEdge(product.Name), B = new OnnxEdge(second.Name), C = scaled,
        }));
        model.Graph.AddNode(new Onnxify.Add("addcmul", new Onnxify.AddInputOutputOptions
        {
            A = new OnnxEdge(input.Name), B = new OnnxEdge(scaled.Name), C = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("AddCmul", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var inputTensor = createTorchTensor(inputValues, [inputValues.Length]);
        using var firstTensor = createTorchTensor(firstValues, [firstValues.Length]);
        using var secondTensor = createTorchTensor(secondValues, [secondValues.Length]);
        using var expectedTensor = global::TorchSharp.torch.addcmul(inputTensor, firstTensor, secondTensor, value: 1.0);
        var expected = readTorchTensor(expectedTensor);
        Assert.Equal(expected, ExecuteOnnxThreeInputs(model, inputValues, firstValues, secondValues));
        Assert.Equal(expected, ExecuteOnnxThreeInputs(emitted.Value!, inputValues, firstValues, secondValues));
        Assert.Equal(expected, ExecuteGeneratedThreeInputs(generated, model, inputValues, firstValues, secondValues, createTorchTensor, readTorchTensor));

        var reimported = Compiler.CreateTreeFromOnnx(emitted.Value!);
        Assert.True(reimported.IsSuccess, FormatDiagnostics(reimported.Diagnostics));
        Assert.Equal("AddCmul", Assert.IsType<CompilerOnnxStep>(Assert.Single(reimported.Value!.Operations)).Descriptor.Name);
    }

    private static T[] ExecuteOnnxThreeInputs<T>(OnnxModel model, T[] inputValues, T[] firstValues, T[] secondValues)
        where T : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-addcmul-{typeof(T).Name}-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<T>(inputValues, [inputValues.Length])),
                NamedOnnxValue.CreateFromTensor("first", new DenseTensor<T>(firstValues, [firstValues.Length])),
                NamedOnnxValue.CreateFromTensor("second", new DenseTensor<T>(secondValues, [secondValues.Length])),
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

    private static T[] ExecuteGeneratedThreeInputs<T>(
        CompilerResult<IFile[]> generated,
        OnnxModel weightsModel,
        T[] inputValues,
        T[] firstValues,
        T[] secondValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTorchTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTorchTensor)
        where T : unmanaged
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.AddCmul{typeof(T).Name}{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static item => item.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, $"addcmul_{typeof(T).Name}", weightsModel);
        using var input = createTorchTensor(inputValues, [inputValues.Length]);
        using var first = createTorchTensor(firstValues, [firstValues.Length]);
        using var second = createTorchTensor(secondValues, [secondValues.Length]);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input, first, second])!;
        return readTorchTensor(output);
    }

    [Theory]
    [InlineData("BitwiseAnd")]
    [InlineData("BitwiseOr")]
    [InlineData("BitwiseXor")]
    public void IntegerBitwiseOperatorsImportAndRunWithBroadcasting(string opType)
    {
        // TorchLib: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py and ops/core.py bitwise converters.
        // ONNX Runtime CPU: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc opset-18 integer kernels.
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2, 2]));
        model.Graph.AddNode(CreateTypedBitwiseNode(opType, left.Name, right.Name, output.Name));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(opType, operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(opType, Assert.Single(emitted.Value!.Graph.Nodes).OpType);

        var leftValues = new[] { 10, 12 };
        var rightValues = new[] { 6, 5 };
        var expected = opType switch
        {
            "BitwiseAnd" => new[] { 2, 0, 4, 4 },
            "BitwiseOr" => new[] { 14, 15, 14, 13 },
            _ => new[] { 12, 15, 10, 9 },
        };
        Assert.Equal(expected, ExecuteOnnxInt32Broadcast(model, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxInt32Broadcast(emitted.Value, leftValues, rightValues));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedInt32BroadcastModule(generated, leftValues, rightValues));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerOutput = opType switch
        {
            "BitwiseAnd" => global::TorchSharp.torch.bitwise_and(eagerLeft, eagerRight),
            "BitwiseOr" => global::TorchSharp.torch.bitwise_or(eagerLeft, eagerRight),
            _ => global::TorchSharp.torch.bitwise_xor(eagerLeft, eagerRight),
        };
        Assert.Equal(expected, eagerOutput.data<int>().ToArray());

        var reverse = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(
            $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return torch.{opType switch { "BitwiseAnd" => "bitwise_and", "BitwiseOr" => "bitwise_or", _ => "bitwise_xor" }}(left, right); }}"));
        Assert.False(reverse.IsSuccess);
        Assert.Contains(reverse.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
    }

    [Theory]
    [InlineData("BitwiseAnd", "Int8")]
    [InlineData("BitwiseOr", "Int8")]
    [InlineData("BitwiseXor", "Int8")]
    [InlineData("BitwiseAnd", "Int16")]
    [InlineData("BitwiseOr", "Int16")]
    [InlineData("BitwiseXor", "Int16")]
    [InlineData("BitwiseAnd", "Int64")]
    [InlineData("BitwiseOr", "Int64")]
    [InlineData("BitwiseXor", "Int64")]
    [InlineData("BitwiseAnd", "UInt8")]
    [InlineData("BitwiseOr", "UInt8")]
    [InlineData("BitwiseXor", "UInt8")]
    public void IntegerBitwiseOperatorsMatchRuntimeAcrossSupportedTypes(string opType, string elementTypeName)
    {
        switch (elementTypeName)
        {
            case "Int8":
                AssertIntegerBitwiseParity(opType, (sbyte)10, (sbyte)12, (sbyte)6, (sbyte)5,
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
                    static tensor => tensor.data<sbyte>().ToArray(),
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => (sbyte)(left & right),
                        "BitwiseOr" => static (left, right) => (sbyte)(left | right),
                        _ => static (left, right) => (sbyte)(left ^ right),
                    },
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => global::TorchSharp.torch.bitwise_and(left, right),
                        "BitwiseOr" => static (left, right) => global::TorchSharp.torch.bitwise_or(left, right),
                        _ => static (left, right) => global::TorchSharp.torch.bitwise_xor(left, right),
                    });
                break;
            case "Int16":
                AssertIntegerBitwiseParity(opType, (short)10, (short)12, (short)6, (short)5,
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int16),
                    static tensor => tensor.data<short>().ToArray(),
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => (short)(left & right),
                        "BitwiseOr" => static (left, right) => (short)(left | right),
                        _ => static (left, right) => (short)(left ^ right),
                    },
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => global::TorchSharp.torch.bitwise_and(left, right),
                        "BitwiseOr" => static (left, right) => global::TorchSharp.torch.bitwise_or(left, right),
                        _ => static (left, right) => global::TorchSharp.torch.bitwise_xor(left, right),
                    });
                break;
            case "Int64":
                AssertIntegerBitwiseParity(opType, 10L, 12L, 6L, 5L,
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int64),
                    static tensor => tensor.data<long>().ToArray(),
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => left & right,
                        "BitwiseOr" => static (left, right) => left | right,
                        _ => static (left, right) => left ^ right,
                    },
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => global::TorchSharp.torch.bitwise_and(left, right),
                        "BitwiseOr" => static (left, right) => global::TorchSharp.torch.bitwise_or(left, right),
                        _ => static (left, right) => global::TorchSharp.torch.bitwise_xor(left, right),
                    });
                break;
            case "UInt8":
                AssertIntegerBitwiseParity(opType, (byte)10, (byte)12, (byte)6, (byte)5,
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Byte),
                    static tensor => tensor.data<byte>().ToArray(),
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => (byte)(left & right),
                        "BitwiseOr" => static (left, right) => (byte)(left | right),
                        _ => static (left, right) => (byte)(left ^ right),
                    },
                    opType switch
                    {
                        "BitwiseAnd" => static (left, right) => global::TorchSharp.torch.bitwise_and(left, right),
                        "BitwiseOr" => static (left, right) => global::TorchSharp.torch.bitwise_or(left, right),
                        _ => static (left, right) => global::TorchSharp.torch.bitwise_xor(left, right),
                    });
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(elementTypeName));
        }
    }

    [Theory]
    [InlineData("BitwiseAnd", "Boolean")]
    [InlineData("BitwiseOr", "Boolean")]
    [InlineData("BitwiseXor", "Boolean")]
    [InlineData("BitwiseAnd", "UInt16")]
    [InlineData("BitwiseOr", "UInt16")]
    [InlineData("BitwiseXor", "UInt16")]
    [InlineData("BitwiseAnd", "UInt32")]
    [InlineData("BitwiseOr", "UInt32")]
    [InlineData("BitwiseXor", "UInt32")]
    [InlineData("BitwiseAnd", "UInt64")]
    [InlineData("BitwiseOr", "UInt64")]
    [InlineData("BitwiseXor", "UInt64")]
    [InlineData("BitwiseAnd", "Float16")]
    [InlineData("BitwiseOr", "Float32")]
    [InlineData("BitwiseXor", "Float64")]
    public void IntegerBitwiseBinaryOperatorsRejectUnsupportedTypes(string opType, string elementTypeName)
    {
        var tensorType = CreateBitwiseTensorType(elementTypeName, [2]);
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", tensorType);
        var right = model.Graph.AddInput("right", tensorType);
        var output = model.Graph.AddOutput("output", tensorType);
        model.Graph.AddNode(CreateTypedBitwiseNode(opType, left.Name, right.Name, output.Name));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("Int8/16/32/64 and UInt8", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("BitwiseAnd")]
    [InlineData("BitwiseOr")]
    [InlineData("BitwiseXor")]
    public void IntegerBitwiseBinaryOperatorsRejectMismatchedInputTypes(string opType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<sbyte>([2]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<short>([2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<sbyte>([2]));
        model.Graph.AddNode(CreateTypedBitwiseNode(opType, left.Name, right.Name, output.Name));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("requires matching input element types", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("bitwise_and", false)]
    [InlineData("bitwise_and", true)]
    [InlineData("bitwise_or", false)]
    [InlineData("bitwise_or", true)]
    [InlineData("bitwise_xor", false)]
    [InlineData("bitwise_xor", true)]
    public void IntegerBitwiseScalarOverloadsAreRejectedWithSourceDiagnostics(string methodName, bool scalarFirst)
    {
        var arguments = scalarFirst ? "3, input" : "input, 3";
        var source = $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return torch.{methodName}({arguments}); }}";

        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        Assert.Contains(result.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Span is not null);
    }

    [Theory]
    [InlineData("BitwiseAnd")]
    [InlineData("BitwiseOr")]
    [InlineData("BitwiseXor")]
    [InlineData("BitwiseNot")]
    public void IntegerBitwiseOperatorsRejectMismatchedOutputType(string opType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<int>([2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<long>([2]));
        if (opType == "BitwiseNot")
        {
            model.Graph.AddNode(new Onnxify.BitwiseNot("bitwise_not", new Onnxify.BitwiseNotInputOutputOptions
            {
                X = new OnnxEdge(input.Name),
                Y = new OnnxEdge(output.Name),
            }));
        }
        else
        {
            var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([2]));
            model.Graph.AddNode(CreateTypedBitwiseNode(opType, input.Name, right.Name, output.Name));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("input and output element types must match", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Boolean")]
    [InlineData("UInt16")]
    [InlineData("UInt32")]
    [InlineData("UInt64")]
    [InlineData("Float16")]
    [InlineData("Float32")]
    [InlineData("Float64")]
    public void IntegerBitwiseNotRejectsUnsupportedTypes(string elementTypeName)
    {
        var tensorType = CreateBitwiseTensorType(elementTypeName, [2]);
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", tensorType);
        var output = model.Graph.AddOutput("output", tensorType);
        model.Graph.AddNode(new Onnxify.BitwiseNot("bitwise_not", new Onnxify.BitwiseNotInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            Y = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("Int8/16/32/64 and UInt8", StringComparison.Ordinal));
    }

    private static void AssertIntegerBitwiseParity<T>(
        string opType,
        T firstLeft,
        T secondLeft,
        T firstRight,
        T secondRight,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTensor,
        Func<T, T, T> applyBitwise,
        Func<global::TorchSharp.torch.Tensor, global::TorchSharp.torch.Tensor, global::TorchSharp.torch.Tensor> applyTorchBitwise)
        where T : unmanaged
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<T>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<T>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<T>([2, 2]));
        model.Graph.AddNode(CreateTypedBitwiseNode(opType, left.Name, right.Name, output.Name));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(opType, operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(opType, Assert.Single(emitted.Value!.Graph.Nodes).OpType);

        var leftValues = new[] { firstLeft, secondLeft };
        var rightValues = new[] { firstRight, secondRight };
        var expected = new[]
        {
            applyBitwise(firstLeft, firstRight), applyBitwise(firstLeft, secondRight),
            applyBitwise(secondLeft, firstRight), applyBitwise(secondLeft, secondRight),
        };
        Assert.Equal(expected, ExecuteOnnxIntegerBitwise(model, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxIntegerBitwise(emitted.Value, leftValues, rightValues));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedIntegerBitwise(generated, leftValues, rightValues, createTensor, readTensor));

        using var eagerLeft = createTensor(leftValues, [2L, 1L]);
        using var eagerRight = createTensor(rightValues, [1L, 2L]);
        using var eagerOutput = applyTorchBitwise(eagerLeft, eagerRight);
        Assert.Equal(expected, readTensor(eagerOutput));
    }

    private static OnnxNode CreateTypedBitwiseNode(string opType, string left, string right, string output)
    {
        var leftEdge = new OnnxEdge(left);
        var rightEdge = new OnnxEdge(right);
        var outputEdge = new OnnxEdge(output);
        return opType switch
        {
            "BitwiseAnd" => new Onnxify.BitwiseAnd("bitwise_node", new Onnxify.BitwiseAndInputOutputOptions
            {
                A = leftEdge, B = rightEdge, C = outputEdge,
            }),
            "BitwiseOr" => new Onnxify.BitwiseOr("bitwise_node", new Onnxify.BitwiseOrInputOutputOptions
            {
                A = leftEdge, B = rightEdge, C = outputEdge,
            }),
            "BitwiseXor" => new Onnxify.BitwiseXor("bitwise_node", new Onnxify.BitwiseXorInputOutputOptions
            {
                A = leftEdge, B = rightEdge, C = outputEdge,
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(opType), opType, "Unsupported integer bitwise operator."),
        };
    }

    private static OnnxTensorType CreateBitwiseTensorType(string elementTypeName, OnnxDimension[] dimensions) => elementTypeName switch
    {
        "Boolean" => OnnxTensorType.Create<bool>(dimensions),
        "Float16" => OnnxTensorType.Create<Half>(dimensions),
        "Float32" => OnnxTensorType.Create<float>(dimensions),
        "Float64" => OnnxTensorType.Create<double>(dimensions),
        "UInt16" => OnnxTensorType.Create<ushort>(dimensions),
        "UInt32" => OnnxTensorType.Create<uint>(dimensions),
        "UInt64" => OnnxTensorType.Create<ulong>(dimensions),
        _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName), elementTypeName, "Unsupported bitwise test fixture type."),
    };

    private static T[] ExecuteOnnxIntegerBitwise<T>(OnnxModel model, T[] leftValues, T[] rightValues)
        where T : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-bitwise-{typeof(T).Name}-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<T>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<T>(rightValues, [1, 2])),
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

    private static T[] ExecuteGeneratedIntegerBitwise<T>(
        CompilerResult<IFile[]> generated,
        T[] leftValues,
        T[] rightValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTensor)
        where T : unmanaged
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Bitwise{typeof(T).Name}{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int32_fmod");
        using var left = createTensor(leftValues, [2L, 1L]);
        using var right = createTensor(rightValues, [1L, 2L]);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return readTensor(output);
    }

    [Fact]
    public void IntegerBitwiseNotImportsAndRuns()
    {
        // TorchLib aten_bitwise_not uses ONNX BitwiseNot for integer tensors and ONNX Not for Boolean tensors.
        // This mapping imports the integer arm; Boolean arm is covered by the existing logical Not operator.
        var values = new[] { 0, 1, -1, int.MinValue, int.MaxValue };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<int>([values.Length]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([values.Length]));
        model.Graph.AddNode(new Onnxify.BitwiseNot("bitwise_not_node", new Onnxify.BitwiseNotInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            Y = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("BitwiseNot", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(values.Select(static value => ~value), ExecuteOnnxInt32Unary(emitted.Value!, values));

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(values.Select(static value => ~value), ExecuteGeneratedInt32UnaryModule(generated, values));
    }

    [Theory]
    [InlineData("Add")]
    [InlineData("Greater")]
    [InlineData("Less")]
    [InlineData("And")]
    [InlineData("Pow")]
    public void BinaryOperatorsRejectInvalidOutputElementTypes(string opType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        OnnxValue left;
        OnnxValue right;
        OnnxValue output;
        switch (opType)
        {
            case "Add":
                left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2]));
                right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([2]));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([2]));
                model.Graph.AddNode(new Onnxify.Add("add", new Onnxify.AddInputOutputOptions
                {
                    A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = new OnnxEdge(output.Name),
                }));
                break;
            case "Less":
                left = model.Graph.AddInput("left", OnnxTensorType.Create<float>([2]));
                right = model.Graph.AddInput("right", OnnxTensorType.Create<float>([2]));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([2]));
                model.Graph.AddNode(new Onnxify.Less("less", new Onnxify.LessInputOutputOptions
                {
                    A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = new OnnxEdge(output.Name),
                }));
                break;
            case "Greater":
                left = model.Graph.AddInput("left", OnnxTensorType.Create<float>([2]));
                right = model.Graph.AddInput("right", OnnxTensorType.Create<float>([2]));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>([2]));
                model.Graph.AddNode(new Onnxify.Greater("greater", new Onnxify.GreaterInputOutputOptions
                {
                    A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = new OnnxEdge(output.Name),
                }));
                break;
            case "And":
                left = model.Graph.AddInput("left", OnnxTensorType.Create<bool>([2]));
                right = model.Graph.AddInput("right", OnnxTensorType.Create<bool>([2]));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2]));
                model.Graph.AddNode(new Onnxify.And("and", new Onnxify.AndInputOutputOptions
                {
                    A = new OnnxEdge(left.Name), B = new OnnxEdge(right.Name), C = new OnnxEdge(output.Name),
                }));
                break;
            case "Pow":
                left = model.Graph.AddInput("left", OnnxTensorType.Create<float>([2]));
                right = model.Graph.AddInput("right", OnnxTensorType.Create<double>([2]));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>([2]));
                model.Graph.AddNode(new Onnxify.Pow("pow", new Onnxify.PowInputOutputOptions
                {
                    X = new OnnxEdge(left.Name), Y = new OnnxEdge(right.Name), Z = new OnnxEdge(output.Name),
                }));
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(opType));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Mod")]
    [InlineData("Neg")]
    [InlineData("Not")]
    public void SpecializedPointwiseOperatorsRejectInvalidOutputElementTypes(string opType)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(2) };
        OnnxValue input;
        OnnxValue output;
        switch (opType)
        {
            case "Mod":
                input = model.Graph.AddInput("left", OnnxTensorType.Create<float>(shape));
                var divisor = model.Graph.AddInput("right", OnnxTensorType.Create<float>(shape));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
                model.Graph.AddNode(new Onnxify.Mod("mod", new Onnxify.ModInputOutputOptions
                {
                    A = new OnnxEdge(input.Name), B = new OnnxEdge(divisor.Name), C = new OnnxEdge(output.Name),
                }));
                break;
            case "Neg":
                input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
                model.Graph.AddNode(new Onnxify.Neg("neg", new Onnxify.NegInputOutputOptions
                {
                    X = new OnnxEdge(input.Name), Y = new OnnxEdge(output.Name),
                }));
                break;
            case "Not":
                input = model.Graph.AddInput("input", OnnxTensorType.Create<bool>(shape));
                output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>(shape));
                model.Graph.AddNode(new Onnxify.Not("not", new Onnxify.NotInputOutputOptions
                {
                    X = new OnnxEdge(input.Name), Y = new OnnxEdge(output.Name),
                }));
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(opType));
        }

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("output element type", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Int8")]
    [InlineData("Int16")]
    [InlineData("Int64")]
    [InlineData("UInt8")]
    public void IntegerBitwiseNotMatchesRuntimeAcrossSupportedTypes(string elementTypeName)
    {
        switch (elementTypeName)
        {
            case "Int8":
                AssertIntegerBitwiseNotParity(new sbyte[] { -10, 0, 1, sbyte.MaxValue },
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int8),
                    static tensor => tensor.data<sbyte>().ToArray());
                break;
            case "Int16":
                AssertIntegerBitwiseNotParity(new short[] { -10, 0, 1, short.MaxValue },
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int16),
                    static tensor => tensor.data<short>().ToArray());
                break;
            case "Int64":
                AssertIntegerBitwiseNotParity(new long[] { -10, 0, 1, long.MaxValue },
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Int64),
                    static tensor => tensor.data<long>().ToArray());
                break;
            case "UInt8":
                AssertIntegerBitwiseNotParity(new byte[] { 0, 1, 10, byte.MaxValue },
                    static (values, shape) => global::TorchSharp.torch.tensor(values, shape, dtype: global::TorchSharp.torch.ScalarType.Byte),
                    static tensor => tensor.data<byte>().ToArray());
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(elementTypeName));
        }
    }

    private static void AssertIntegerBitwiseNotParity<T>(
        T[] values,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTensor)
        where T : unmanaged, System.Numerics.IBitwiseOperators<T, T, T>
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<T>([values.Length]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<T>([values.Length]));
        model.Graph.AddNode(new Onnxify.BitwiseNot("bitwise_not_node", new Onnxify.BitwiseNotInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            Y = new OnnxEdge(output.Name),
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("BitwiseNot", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        var expected = values.Select(static value => ~value).ToArray();
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(expected, ExecuteOnnxIntegerBitwiseNot(model, values));
        Assert.Equal(expected, ExecuteOnnxIntegerBitwiseNot(emitted.Value!, values));
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteGeneratedIntegerBitwiseNot(generated, values, createTensor, readTensor));

        using var eagerInput = createTensor(values, [values.Length]);
        using var eagerOutput = global::TorchSharp.torch.bitwise_not(eagerInput);
        Assert.Equal(expected, readTensor(eagerOutput));
    }

    private static T[] ExecuteOnnxIntegerBitwiseNot<T>(OnnxModel model, T[] values)
        where T : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-bitwise-not-{typeof(T).Name}-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<T>(values, [values.Length])),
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

    private static T[] ExecuteGeneratedIntegerBitwiseNot<T>(
        CompilerResult<IFile[]> generated,
        T[] values,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTensor)
        where T : unmanaged
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.BitwiseNot{typeof(T).Name}{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int32_bitwise_unary");
        using var input = createTensor(values, [values.Length]);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return readTensor(output);
    }

    [Theory]
    [InlineData("LEFT")]
    [InlineData("RIGHT")]
    public void BitShiftImportsAndRunsWithUInt8Broadcasting(string direction)
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_bitwise_left_shift/aten_bitwise_right_shift.
        // ONNX Runtime CPU: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (BitShiftOpTest.BroadcastYLeft, BroadcastXRight_Uint8).
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 18 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<byte>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<byte>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<byte>([2, 2]));
        model.Graph.AddNode(new Onnxify.BitShift("bitshift_node", new Onnxify.BitShiftInputOutputOptions
        {
            X = new OnnxEdge(left.Name),
            Y = new OnnxEdge(right.Name),
            Z = new OnnxEdge(output.Name),
            Direction = direction,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("BitShift", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.ImportOnly, operation.Descriptor.Capability);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains(
            direction == "LEFT" ? "torch.bitwise_left_shift" : "torch.bitwise_right_shift",
            generated.SourceCode(),
            StringComparison.Ordinal);

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(direction, Assert.Single(emitted.Value!.Graph.Nodes).Attributes
            .Single(static attribute => attribute.Name == "direction").GetValue());

        var leftValues = new byte[] { 16, 4 };
        var rightValues = new byte[] { 1, 2 };
        var expected = direction == "LEFT"
            ? new byte[] { 32, 64, 8, 16 }
            : new byte[] { 8, 4, 2, 1 };
        Assert.Equal(expected, ExecuteOnnxUInt8Broadcast(model, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxUInt8Broadcast(emitted.Value, leftValues, rightValues));

        Assert.Equal(expected, ExecuteGeneratedUInt8BroadcastModule(generated, leftValues, rightValues));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var eagerOutput = direction == "LEFT"
            ? global::TorchSharp.torch.bitwise_left_shift(eagerLeft, eagerRight)
            : global::TorchSharp.torch.bitwise_right_shift(eagerLeft, eagerRight);
        Assert.Equal(expected, eagerOutput.data<byte>().ToArray());

        var sourceMethod = direction == "LEFT" ? "bitwise_left_shift" : "bitwise_right_shift";
        var reverse = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(
            $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return torch.{sourceMethod}(left, right); }}"));
        Assert.False(reverse.IsSuccess);
        Assert.Contains(reverse.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
    }

    [Theory]
    [InlineData("LEFT", "UInt32")]
    [InlineData("RIGHT", "UInt32")]
    [InlineData("LEFT", "UInt64")]
    [InlineData("RIGHT", "UInt64")]
    public void BitShiftUInt32AndUInt64MatchRuntime(string direction, string elementTypeName)
    {
        if (elementTypeName == "UInt32")
        {
            AssertUnsignedBitShiftParity(
                direction,
                new uint[] { 16, 4 },
                new uint[] { 1, 2 },
                direction == "LEFT"
                    ? static (left, right) => left << (int)right
                    : static (left, right) => left >> (int)right);
        }
        else
        {
            AssertUnsignedBitShiftParity(
                direction,
                new ulong[] { 16, 4 },
                new ulong[] { 1, 2 },
                direction == "LEFT"
                    ? static (left, right) => left << (int)right
                    : static (left, right) => left >> (int)right);
        }
    }

    private static void AssertUnsignedBitShiftParity<T>(
        string direction,
        T[] leftValues,
        T[] rightValues,
        Func<T, T, T> applyShift)
        where T : unmanaged
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 18 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<T>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<T>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<T>([2, 2]));
        model.Graph.AddNode(new Onnxify.BitShift("bitshift_node", new Onnxify.BitShiftInputOutputOptions
        {
            X = new OnnxEdge(left.Name),
            Y = new OnnxEdge(right.Name),
            Z = new OnnxEdge(output.Name),
            Direction = direction,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("BitShift", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.ImportOnly, operation.Descriptor.Capability);
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(direction, Assert.Single(emitted.Value!.Graph.Nodes).Attributes
            .Single(static attribute => attribute.Name == "direction").GetValue());
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains(direction == "LEFT" ? "torch.bitwise_left_shift" : "torch.bitwise_right_shift", generated.SourceCode(), StringComparison.Ordinal);
        var compilation = CSharpCompilation.Create(
            $"Onnxify.BitShift{typeof(T).Name}{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));

        var expected = new[]
        {
            applyShift(leftValues[0], rightValues[0]), applyShift(leftValues[0], rightValues[1]),
            applyShift(leftValues[1], rightValues[0]), applyShift(leftValues[1], rightValues[1]),
        };
        Assert.Equal(expected, ExecuteOnnxIntegerBitwise(model, leftValues, rightValues));
        Assert.Equal(expected, ExecuteOnnxIntegerBitwise(emitted.Value, leftValues, rightValues));
    }

    [Theory]
    [InlineData("Int8")]
    [InlineData("Int16")]
    [InlineData("Int32")]
    [InlineData("Int64")]
    [InlineData("UInt16")]
    [InlineData("Float16")]
    [InlineData("Float32")]
    [InlineData("Float64")]
    [InlineData("Boolean")]
    public void BitShiftRejectsUnsupportedOnnxRuntimeCpuInputTypes(string elementTypeName)
    {
        // Runtime type support: third_party/onnxruntime/onnxruntime/core/providers/cpu/math/element_wise_ops.cc (BitShift kernel registrations).
        var tensorType = elementTypeName switch
        {
            "Int8" => OnnxTensorType.Create<sbyte>([2]),
            "Int16" => OnnxTensorType.Create<short>([2]),
            "Int32" => OnnxTensorType.Create<int>([2]),
            "Int64" => OnnxTensorType.Create<long>([2]),
            "UInt16" => OnnxTensorType.Create<ushort>([2]),
            "Float16" => OnnxTensorType.Create<Half>([2]),
            "Float32" => OnnxTensorType.Create<float>([2]),
            "Float64" => OnnxTensorType.Create<double>([2]),
            "Boolean" => OnnxTensorType.Create<bool>([2]),
            _ => throw new ArgumentOutOfRangeException(nameof(elementTypeName)),
        };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 18 });
        var left = model.Graph.AddInput("left", tensorType);
        var right = model.Graph.AddInput("right", tensorType);
        var output = model.Graph.AddOutput("output", tensorType);
        model.Graph.AddNode(new Onnxify.BitShift("bitshift_node", new Onnxify.BitShiftInputOutputOptions
        {
            X = new OnnxEdge(left.Name),
            Y = new OnnxEdge(right.Name),
            Z = new OnnxEdge(output.Name),
            Direction = "LEFT",
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(
            imported.Diagnostics,
            diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported
                && diagnostic.Message.Contains("UInt8, UInt32, and UInt64", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("LEFT")]
    [InlineData("RIGHT")]
    public void SignedInt32BitwiseShiftPatternsImportAndRun(string direction)
    {
        // TorchLib: third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py::aten_bitwise_left_shift/aten_bitwise_right_shift.
        // ONNX Runtime CPU: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (BitShiftOpTest.BroadcastYLeft, BitShiftOpTest.BroadcastXRight_Uint8).
        var model = CreateSignedBitwiseShiftModel(direction, useInt64: false);
        if (direction == "RIGHT")
        {
            Assert.Equal(typeof(uint), model.Graph.Initializers.Single(static tensor => tensor.Name == "mask").DataType);
        }
        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Empty(imported.Value!.Initializers);
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        var expectedOperation = direction == "LEFT" ? "BitwiseLeftShift" : "BitwiseRightShift";
        var expectedCall = direction == "LEFT" ? "bitwise_left_shift" : "bitwise_right_shift";
        Assert.Equal(expectedOperation, operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.ImportOnly, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.False(emitted.IsSuccess);
        Assert.Contains(emitted.Diagnostics, diagnostic => diagnostic.Severity == CompilerDiagnosticSeverity.Error);

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains($"torch.{expectedCall}(left, right)", generated.SourceCode(), StringComparison.Ordinal);

        var leftValues = direction == "LEFT" ? new[] { 16, 4 } : new[] { -16, -8 };
        var rightValues = new[] { 1, 2 };
        var expected = direction == "LEFT"
            ? new[] { 32, 64, 8, 16 }
            : new[] { -8, -4, -4, -2 };
        Assert.Equal(expected, ExecuteOnnxInt32Broadcast(model, leftValues, rightValues));
        Assert.Equal(expected, ExecuteGeneratedInt32BroadcastModule(generated, leftValues, rightValues));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var eager = direction == "LEFT"
            ? global::TorchSharp.torch.bitwise_left_shift(eagerLeft, eagerRight)
            : global::TorchSharp.torch.bitwise_right_shift(eagerLeft, eagerRight);
        Assert.Equal(expected, eager.data<int>().ToArray());

        var reverse = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(
            $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) {{ return torch.{expectedCall}(left, right); }}"));
        Assert.False(reverse.IsSuccess);
        Assert.Contains(reverse.Diagnostics, diagnostic => diagnostic.Code == CompilerDiagnosticCodes.Unsupported);
    }

    [Fact]
    public void SignedInt64BitwiseRightShiftRecognizesAllOnesMaskExactly()
    {
        var model = CreateSignedBitwiseShiftModel("RIGHT", useInt64: true);
        Assert.Equal(typeof(ulong), model.Graph.Initializers.Single(static tensor => tensor.Name == "mask").DataType);
        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Empty(imported.Value!.Initializers);
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal("BitwiseRightShift", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.ImportOnly, operation.Descriptor.Capability);

        var leftValues = new long[] { -16, -8 };
        var rightValues = new long[] { 1, 2 };
        var expected = new long[] { -8, -4, -4, -2 };
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteOnnxInt64Broadcast(model, leftValues, rightValues));
        Assert.Equal(expected, ExecuteGeneratedInt64BroadcastModule(generated, leftValues, rightValues));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var eager = global::TorchSharp.torch.bitwise_right_shift(eagerLeft, eagerRight);
        Assert.Equal(expected, eager.data<long>().ToArray());
    }

    [Fact]
    public void SignedInt8BitwiseLeftShiftImportsAndRuns()
    {
        var model = CreateSignedBitwiseShiftModel("LEFT", useInt64: false, useInt8: true);
        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Empty(imported.Value!.Initializers);
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value.Operations));
        Assert.Equal("BitwiseLeftShift", operation.Descriptor.Name);

        var leftValues = new sbyte[] { -16, -8 };
        var rightValues = new sbyte[] { 1, 2 };
        var expected = new sbyte[] { -32, -64, -16, -32 };
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Equal(expected, ExecuteOnnxInt8Broadcast(model, leftValues, rightValues));
        Assert.Equal(expected, ExecuteGeneratedInt8BroadcastModule(generated, leftValues, rightValues));

        using var eagerLeft = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int8);
        using var eagerRight = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int8);
        using var eager = global::TorchSharp.torch.bitwise_left_shift(eagerLeft, eagerRight);
        Assert.Equal(expected, eager.data<sbyte>().ToArray());
    }

    [Fact]
    public void SignedInt8BitwiseRightShiftReportsMissingWhereKernel()
    {
        var model = CreateSignedBitwiseShiftModel("RIGHT", useInt64: false, useInt8: true);

        var imported = Compiler.CreateTreeFromOnnx(model);

        Assert.False(imported.IsSuccess);
        Assert.Contains(imported.Diagnostics, diagnostic =>
            diagnostic.Code == CompilerDiagnosticCodes.Unsupported
            && diagnostic.Message.Contains("Where", StringComparison.Ordinal)
            && diagnostic.Message.Contains("Int8 CPU kernel", StringComparison.Ordinal));
    }

    [Fact]
    public void LerpCompositeSupportsTensorWeightAndMatchesRuntime()
    {
        // TorchLib converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops/core.py (aten_lerp, Tensor weight form).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Less, MathOpTest.Where, MathOpTest.Add_float, MathOpTest.Sub_float, MathOpTest.Mul_float).
        var startValues = new[] { -2f, 1f, 4f };
        var endValues = new[] { 2f, 5f, -2f };
        var weightValues = new[] { 0.25f, 0.5f, 0.75f };
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor start, global::TorchSharp.torch.Tensor end, global::TorchSharp.torch.Tensor weight) { return torch.lerp(start, end, weight); }";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations));
        Assert.Equal("Lerp", operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var emitted = Compiler.GenerateOnnx(tree.Value);

        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["Sub", "Mul", "Add", "Sub", "Mul", "Sub", "Less", "Where"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var start = global::TorchSharp.torch.tensor(startValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var end = global::TorchSharp.torch.tensor(endValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var weight = global::TorchSharp.torch.tensor(weightValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = global::TorchSharp.torch.lerp(start, end, weight);
        AssertClose(eagerOutput.data<float>().ToArray(), ExecuteOnnxThreeInputs(
            emitted.Value,
            ["start", "end", "weight"],
            [startValues, endValues, weightValues]));
        AssertClose(eagerOutput.data<float>().ToArray(), AssertCompositeRoundTrip(
            emitted.Value,
            "Lerp",
            startValues,
            endValues,
            weightValues));
    }

    [Fact]
    public void LerpTensorWeightSupportsFloat64RuntimeParity()
    {
        var startValues = new[] { -2d, 1d, 4d };
        var endValues = new[] { 2d, 5d, -2d };
        var weightValues = new[] { 0.25d, 0.5d, 0.75d };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new[] { new OnnxDimension<long>(3) };
        var startInput = model.Graph.AddInput("start", OnnxTensorType.Create<double>(shape));
        var endInput = model.Graph.AddInput("end", OnnxTensorType.Create<double>(shape));
        var weightInput = model.Graph.AddInput("weight", OnnxTensorType.Create<double>(shape));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        var difference = model.Graph.AddValue("difference", OnnxTensorType.Create<double>(shape));
        var weightedDifference = model.Graph.AddValue("weighted_difference", OnnxTensorType.Create<double>(shape));
        var nearStart = model.Graph.AddValue("near_start", OnnxTensorType.Create<double>(shape));
        var oneMinusWeight = model.Graph.AddValue("one_minus_weight", OnnxTensorType.Create<double>(shape));
        var correction = model.Graph.AddValue("correction", OnnxTensorType.Create<double>(shape));
        var nearEnd = model.Graph.AddValue("near_end", OnnxTensorType.Create<double>(shape));
        var condition = model.Graph.AddValue("condition", OnnxTensorType.Create<bool>(shape));
        var one = model.Graph.AddTensor("one", [], [1d]);
        var half = model.Graph.AddTensor("half", [], [0.5d]);
        model.Graph.AddNode(new Onnxify.Sub("difference_node", new Onnxify.SubInputOutputOptions
        {
            A = endInput, B = startInput, C = difference,
        }));
        model.Graph.AddNode(new Onnxify.Mul("weighted_difference_node", new Onnxify.MulInputOutputOptions
        {
            A = weightInput, B = difference, C = weightedDifference,
        }));
        model.Graph.AddNode(new Onnxify.Add("near_start_node", new Onnxify.AddInputOutputOptions
        {
            A = startInput, B = weightedDifference, C = nearStart,
        }));
        model.Graph.AddNode(new Onnxify.Sub("one_minus_weight_node", new Onnxify.SubInputOutputOptions
        {
            A = one, B = weightInput, C = oneMinusWeight,
        }));
        model.Graph.AddNode(new Onnxify.Mul("correction_node", new Onnxify.MulInputOutputOptions
        {
            A = difference, B = oneMinusWeight, C = correction,
        }));
        model.Graph.AddNode(new Onnxify.Sub("near_end_node", new Onnxify.SubInputOutputOptions
        {
            A = endInput, B = correction, C = nearEnd,
        }));
        model.Graph.AddNode(new Onnxify.Less("weight_below_half", new Onnxify.LessInputOutputOptions
        {
            A = weightInput, B = half, C = condition,
        }));
        model.Graph.AddNode(new Onnxify.Where("lerp", new Onnxify.WhereInputOutputOptions
        {
            Condition = condition, X = nearStart, Y = nearEnd, Output = output,
        }));

        var tree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Equal("Lerp", Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Value!.Operations)).Descriptor.Name);

        var emitted = Compiler.GenerateOnnx(tree.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        var generated = Compiler.GenerateSourceCode(tree.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));

        using var start = global::TorchSharp.torch.tensor(startValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var end = global::TorchSharp.torch.tensor(endValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var weight = global::TorchSharp.torch.tensor(weightValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = global::TorchSharp.torch.lerp(start, end, weight);
        var expected = eagerOutput.data<double>().ToArray();

        AssertCloseDouble(expected, ExecuteOnnxDoubleThreeInputs(emitted.Value!, startValues, endValues, weightValues));
        AssertCloseDouble(expected, ExecuteGeneratedDoubleThreeInputsModule(generated, emitted.Value!, startValues, endValues, weightValues));
    }

    [Fact]
    public void LerpCompositeSupportsScalarWeightAndMatchesRuntime()
    {
        // TorchLib converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops/core.py (aten_lerp, Scalar weight form).
        // ONNX Runtime cases: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (MathOpTest.Less, MathOpTest.Where, MathOpTest.Add_float, MathOpTest.Sub_float, MathOpTest.Mul_float).
        var startValues = new[] { -2f, 1f, 4f };
        var endValues = new[] { 2f, 5f, -2f };
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor start, global::TorchSharp.torch.Tensor end) { return torch.lerp(start, end, 0.25f); }";
        var tree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(source));

        Assert.True(tree.IsSuccess, FormatDiagnostics(tree.Diagnostics));
        Assert.Single(tree.Value!.Initializers);

        var emitted = Compiler.GenerateOnnx(tree.Value);

        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var start = global::TorchSharp.torch.tensor(startValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var end = global::TorchSharp.torch.tensor(endValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = global::TorchSharp.torch.lerp(start, end, 0.25);
        AssertClose(eagerOutput.data<float>().ToArray(), ExecuteOnnxThreeInputs(
            emitted.Value!,
            ["start", "end"],
            [startValues, endValues]));
        AssertClose(eagerOutput.data<float>().ToArray(), AssertCompositeRoundTrip(
            emitted.Value!,
            "Lerp",
            startValues,
            endValues));
    }

    [Theory]
    [InlineData("public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float divisor) { return input.remainder(divisor); }")]
    [InlineData("public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float dividend) { return torch.remainder(dividend, input); }")]
    [InlineData("public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor start, global::TorchSharp.torch.Tensor end, float weight) { return torch.lerp(start, end, weight); }")]
    [InlineData("public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, global::TorchSharp.torch.Tensor first, global::TorchSharp.torch.Tensor second, float value) { return torch.addcdiv(input, first, second, value: value); }")]
    [InlineData("public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float divisor) { return torch.fmod(input, divisor); }")]
    [InlineData("public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input, float dividend) { return torch.fmod(dividend, input); }")]
    public void CompositePointwiseMappingsRejectDynamicScalarArguments(string source)
    {
        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.NotNull(diagnostic.Span);
    }

    [Fact]
    public void TorchAtan2ReportsUnsupportedInsteadOfUsingInexactTorchLibDecomposition()
    {
        // TorchLib aten_atan2 in third_party/onnxscript/onnxscript/function_libs/torch_lib/ops/core.py maps every NaN result to zero, including NaN inputs and inf/inf.
        const string source = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor y, global::TorchSharp.torch.Tensor x) { return global::TorchSharp.torch.atan2(y, x); }";

        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.NotNull(diagnostic.Span);
    }

    [Theory]
    [MemberData(nameof(UnaryPointwiseCases))]
    public void UnaryPointwiseMappingsAreBidirectionalAndMatchOnnxRuntime(
        string onnxName,
        string torchMethod,
        Func<float, float> expected
    )
    {
        // Torch converter cases: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (the matching aten_{operator} entry).
        // ONNX Runtime semantics: third_party/onnxruntime/onnxruntime/test/providers/cpu/math/element_wise_ops_test.cc (the corresponding MathOpTest case; Erf is covered by MathOpTest.Erf).
        var inputValues = onnxName switch
        {
            "Abs" or "Neg" => new[] { -2f, -0.5f, 3f },
            "Exp" => new[] { -2f, 0f, 1f },
            "Log" or "Sqrt" => new[] { 0.25f, 1f, 4f },
            "Floor" or "Ceil" => new[] { -1.5f, 0.5f, 2.1f },
            "Tan" or "Asin" or "Acos" => new[] { -0.5f, 0f, 0.5f },
            "Atan" or "Sinh" or "Cosh" or "Asinh" => new[] { -1f, 0f, 1f },
            "Acosh" => new[] { 1f, 1.5f, 3f },
            "Atanh" => new[] { -0.5f, 0f, 0.5f },
            "Reciprocal" => new[] { -2f, 0.5f, 2f },
            "Round" => new[] { -1.5f, 0.5f, 2.1f },
            _ => new[] { -1f, 0f, 1f },
        };
        var expectedValues = inputValues.Select(expected).ToArray();
        var model = CreateUnaryModel(onnxName);
        var onnxTree = Compiler.CreateTreeFromOnnx(model);
        Assert.True(onnxTree.IsSuccess, FormatDiagnostics(onnxTree.Diagnostics));
        var onnxOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(onnxTree.Value!.Operations));
        Assert.Equal(CompilerOperationCapability.Bidirectional, onnxOperation.Descriptor.Capability);
        Assert.Equal(onnxName, onnxOperation.Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(onnxTree.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        AssertClose(expectedValues, ExecuteGeneratedUnaryModule(generated, inputValues));

        var expression = onnxName == "Neg" ? "-input" : $"input.{torchMethod}()";
        var torchTree = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(
            $"public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {{ return {expression}; }}"));
        Assert.True(torchTree.IsSuccess, FormatDiagnostics(torchTree.Diagnostics));
        var torchOperation = Assert.IsType<CompilerOnnxStep>(Assert.Single(torchTree.Value!.Operations));
        Assert.Equal(onnxOperation.Descriptor, torchOperation.Descriptor);
        var emitted = Compiler.GenerateOnnx(torchTree.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(onnxName, Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        AssertClose(expectedValues, ExecuteOnnxUnary(emitted.Value!, inputValues));
    }

    [Fact]
    public void TorchSignMappingMatchesTorchSharpForNaNInfinityAndSignedZero()
    {
        var inputValues = new[] { float.NegativeInfinity, -1f, -0f, 0f, 1f, float.PositiveInfinity, float.NaN };
        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var eagerOutput = eagerInput.sign();
        var expected = eagerOutput.data<float>().ToArray();

        var torchSource = "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return input.sign(); }";
        var scanned = Compiler.CreateTreeFromTorchSharp(CompilerTestSource.WithFloat32TensorInputs(torchSource));
        Assert.True(scanned.IsSuccess, FormatDiagnostics(scanned.Diagnostics));
        var generated = Compiler.GenerateSourceCode(scanned.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(scanned.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["IsNaN", "Sign", "Where"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));
        var actual = ExecuteOnnxUnary(emitted.Value!, inputValues);

        AssertSpecialFloatResultsEqual(expected, actual);
        AssertSpecialFloatResultsEqual(expected, ExecuteGeneratedUnaryModule(generated, inputValues, emitted.Value));
    }

    [Fact]
    public void ImportedOnnxSignGeneratesTorchSharpThatPreservesOnnxNaNBehavior()
    {
        var inputValues = new[] { float.NegativeInfinity, -1f, -0f, 0f, 1f, float.PositiveInfinity, float.NaN };
        var model = CreateUnaryModel("Sign", inputValues.Length);
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("torch.where(torch.isnan(input), input, input.sign())", generated.SourceCode(), StringComparison.Ordinal);

        var expected = ExecuteOnnxUnary(model, inputValues);
        var actual = ExecuteGeneratedUnaryModule(generated, inputValues, model);
        AssertSpecialFloatResultsEqual(expected, actual);
    }

    [Fact]
    public void TorchSignFloat64CompositePreservesNaNAndRoundTrips()
    {
        var inputValues = new[] { double.NegativeInfinity, -1d, -0d, 0d, 1d, double.PositiveInfinity, double.NaN };
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new[] { new OnnxDimension<long>(inputValues.Length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<double>(dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(dimensions));
        model.Graph.AddNode(new OnnxNode(
            "torch_sign",
            "Sign",
            "com.onnxify.compiler",
            string.Empty,
            [input],
            [output],
            []));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        Assert.Equal(["IsNaN", "Sign", "Where"], emitted.Value!.Graph.Nodes.Select(static node => node.OpType));

        using var eagerInput = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var eagerOutput = eagerInput.sign();
        var expected = eagerOutput.data<double>().ToArray();
        AssertSpecialDoubleResultsEqual(expected, ExecuteOnnxDoubleUnary(emitted.Value!, inputValues));
    }

    private static void AssertSpecialFloatResultsEqual(float[] expected, float[] actual)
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
                Assert.Equal(BitConverter.SingleToInt32Bits(expected[index]), BitConverter.SingleToInt32Bits(actual[index]));
            }
        }
    }

    private static void AssertSpecialDoubleResultsEqual(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            if (double.IsNaN(expected[index]))
            {
                Assert.True(double.IsNaN(actual[index]), $"Expected NaN at index {index}, got {actual[index]}.");
                continue;
            }

            Assert.Equal(expected[index], actual[index]);
            if (expected[index] == 0d)
            {
                Assert.Equal(BitConverter.DoubleToInt64Bits(expected[index]), BitConverter.DoubleToInt64Bits(actual[index]));
            }
        }
    }

    private static float[] AssertCompositeRoundTrip(OnnxModel model, string mappingName, params float[][] inputValues)
    {
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var operation = Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations));
        Assert.Equal(mappingName, operation.Descriptor.Name);
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        Assert.Contains("forward", generated.SourceCode(), StringComparison.Ordinal);
        return ExecuteGeneratedComposite(generated, inputValues, model);
    }

    private static float[] ExecuteGeneratedComposite(
        CompilerResult<IFile[]> generated,
        IReadOnlyList<float[]> inputValues,
        OnnxModel weightsModel
    )
    {
        var source = generated.SourceCode();
        var assemblyName = $"Onnxify.GeneratedComposite{Guid.NewGuid():N}";
        var references = ((string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES"))!
            .Split(Path.PathSeparator)
            .Select(static path => MetadataReference.CreateFromFile(path))
            .Append(MetadataReference.CreateFromFile(typeof(global::TorchSharp.torch.Tensor).Assembly.Location));
        var compilation = CSharpCompilation.Create(
            assemblyName,
            [CSharpSyntaxTree.ParseText(source)],
            references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine,
            emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));

        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.GetMethod("forward") is not null);
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "composite-round-trip", weightsModel);
        var tensors = inputValues.Select(values => (IDisposable)global::TorchSharp.torch.tensor(
            values,
            [values.Length],
            dtype: global::TorchSharp.torch.ScalarType.Float32)).ToArray();
        try
        {
            var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!
                .Invoke(module, tensors.Cast<object>().ToArray())!;
            using (output)
            {
                return output.data<float>().ToArray();
            }
        }
        finally
        {
            foreach (var tensor in tensors)
            {
                tensor.Dispose();
            }
        }
    }

    private static OnnxModel CreateBinaryModel(string opType, long[] leftShape, long[] rightShape, long[]? outputShape = null)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<float>(leftShape.Select(static dimension => new OnnxDimension<long>(dimension))));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<float>(rightShape.Select(static dimension => new OnnxDimension<long>(dimension))));
        var output = model.Graph.AddOutput(
            "output",
            OnnxTensorType.Create<float>((outputShape ?? [2, 3]).Select(static dimension => new OnnxDimension<long>(dimension))));
        model.Graph.AddNode(opType.ToLowerInvariant(), opType, string.Empty, string.Empty, [left, right], [output], []);
        return model;
    }

    private static OnnxModel CreateUnaryModel(string opType, int size = 3)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new[] { new OnnxDimension<long>(size) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(dimensions));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(dimensions));
        model.Graph.AddNode(opType.ToLowerInvariant(), opType, string.Empty, string.Empty, [input], [output], []);
        return model;
    }

    private static OnnxModel CreateModModel(long fmod)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var dimensions = new[] { new OnnxDimension<long>(2), new OnnxDimension<long>(3) };
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<float>(dimensions));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<float>([new OnnxDimension<long>(3)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(dimensions));
        model.Graph.AddNode(new Onnxify.Mod(
            "mod",
            new Onnxify.ModInputOutputOptions
            {
                A = left,
                B = right,
                Fmod = fmod,
                C = output,
            }));
        return model;
    }

    private static OnnxModel CreateTypedModModel(string leftElementType, string rightElementType, long fmod)
    {
        static OnnxTensorType TensorType(string elementType, OnnxDimension[] dimensions) => elementType switch
        {
            "BFloat16" => OnnxTensorType.Create<BFloat16>(dimensions),
            "Boolean" => OnnxTensorType.Create<bool>(dimensions),
            "Float16" => OnnxTensorType.Create<Half>(dimensions),
            "Float32" => OnnxTensorType.Create<float>(dimensions),
            "Float64" => OnnxTensorType.Create<double>(dimensions),
            "Int8" => OnnxTensorType.Create<sbyte>(dimensions),
            "Int16" => OnnxTensorType.Create<short>(dimensions),
            "Int32" => OnnxTensorType.Create<int>(dimensions),
            "Int64" => OnnxTensorType.Create<long>(dimensions),
            "UInt8" => OnnxTensorType.Create<byte>(dimensions),
            "UInt16" => OnnxTensorType.Create<ushort>(dimensions),
            _ => throw new ArgumentOutOfRangeException(nameof(elementType), elementType, "Unsupported Mod test type."),
        };

        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", TensorType(leftElementType, [2, 1]));
        var right = model.Graph.AddInput("right", TensorType(rightElementType, [1, 2]));
        var output = model.Graph.AddOutput("output", TensorType(leftElementType, [2, 2]));
        model.Graph.AddNode(new Onnxify.Mod("mod", new Onnxify.ModInputOutputOptions
        {
            A = left,
            B = right,
            Fmod = fmod,
            C = output,
        }));
        return model;
    }

    private static OnnxModel CreateInt32ModModel()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<int>([2, 3]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<int>([3]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2, 3]));
        model.Graph.AddNode(new Onnxify.Mod(
            "mod",
            new Onnxify.ModInputOutputOptions
            {
                A = left,
                B = right,
                Fmod = 0,
                C = output,
            }));
        return model;
    }

    private static OnnxModel CreateWhereModel()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var matrixShape = new[] { new OnnxDimension<long>(2), new OnnxDimension<long>(3) };
        var condition = model.Graph.AddInput("condition", OnnxTensorType.Create<bool>(matrixShape));
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<float>(matrixShape));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<float>([new OnnxDimension<long>(3)]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<float>(matrixShape));
        model.Graph.AddNode("where", "Where", string.Empty, string.Empty, [condition, left, right], [output], []);
        return model;
    }

    private static float[] ExecuteGeneratedModule(
        CompilerResult<IFile[]> generated,
        float[] leftValues,
        float[]? rightValues,
        OnnxModel? weightsModel = null
    )
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Arithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "arithmetic", weightsModel);
        var leftShape = leftValues.Length == 6 ? new long[] { 2, 3 } : [leftValues.Length];
        using var left = global::TorchSharp.torch.tensor(leftValues, leftShape, dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = rightValues is null
            ? null
            : global::TorchSharp.torch.tensor(rightValues, rightValues.Length == 1 ? [] : [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(
            module,
            right is null ? [left] : [left, right])!;
        return output.data<float>().ToArray();
    }

    private static float[] ExecuteGeneratedBroadcastModule(
        CompilerResult<IFile[]> generated,
        float[] leftValues,
        long[] leftShape,
        float[] rightValues,
        long[] rightShape)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Broadcast{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "broadcast");
        using var left = global::TorchSharp.torch.tensor(leftValues, leftShape, dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, rightShape, dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<float>().ToArray();
    }

    private static double[] ExecuteGeneratedDoubleBroadcastModule(CompilerResult<IFile[]> generated, double[] leftValues, double[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.DoubleBroadcast{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "double_broadcast");
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<double>().ToArray();
    }

    private static double[] ExecuteGeneratedDoubleThreeInputsModule(
        CompilerResult<IFile[]> generated,
        OnnxModel weightsModel,
        double[] startValues,
        double[] endValues,
        double[] weightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.DoubleThreeInput{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "double_lerp", weightsModel);
        using var start = global::TorchSharp.torch.tensor(startValues, [startValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var end = global::TorchSharp.torch.tensor(endValues, [endValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var weight = global::TorchSharp.torch.tensor(weightValues, [weightValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [start, end, weight])!;
        return output.data<double>().ToArray();
    }

    private static double[] ExecuteOnnxDoubleThreeInputs(OnnxModel model, double[] startValues, double[] endValues, double[] weightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-double-three-input-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("start", new DenseTensor<double>(startValues, [startValues.Length])),
                NamedOnnxValue.CreateFromTensor("end", new DenseTensor<double>(endValues, [endValues.Length])),
                NamedOnnxValue.CreateFromTensor("weight", new DenseTensor<double>(weightValues, [weightValues.Length])),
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

    private static double[] ExecuteOnnxDouble(OnnxModel model, double[] leftValues, double[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-double-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<double>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<double>(rightValues, [1, 2])),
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

    private static double[] ExecuteOnnxDoubleBroadcast(OnnxModel model, double[] leftValues, double[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-double-broadcast-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<double>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<double>(rightValues, [1, 2])),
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

    private static float[] ExecuteOnnxHalfBroadcast(OnnxModel model, float[] leftValues, float[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-float16-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var left = leftValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var right = rightValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var output = new global::Microsoft.ML.OnnxRuntime.Float16[4];
            using var leftBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance,
                left,
                TensorElementType.Float16,
                [2, 1],
                left.Length * sizeof(ushort));
            using var rightBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance,
                right,
                TensorElementType.Float16,
                [1, 2],
                right.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance,
                output,
                TensorElementType.Float16,
                [2, 2],
                output.Length * sizeof(ushort));
            session.Run(["left", "right"], [leftBuffer, rightBuffer], ["output"], [outputBuffer]);
            return output.Select(static value => (float)value).ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static float[] ExecuteOnnxHalfUnary(OnnxModel model, float[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-float16-unary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var input = inputValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var output = new global::Microsoft.ML.OnnxRuntime.Float16[inputValues.Length];
            using var inputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, input, TensorElementType.Float16, [input.Length], input.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, output, TensorElementType.Float16, [output.Length], output.Length * sizeof(ushort));
            session.Run(["input"], [inputBuffer], ["output"], [outputBuffer]);
            return output.Select(static value => (float)value).ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static float[] ExecuteOnnxHalfThreeInputs(
        OnnxModel model,
        float[] inputValues,
        float[] firstValues,
        float[] secondValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-float16-ternary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var input = inputValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var first = firstValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var second = secondValues.Select(static value => (global::Microsoft.ML.OnnxRuntime.Float16)value).ToArray();
            var output = new global::Microsoft.ML.OnnxRuntime.Float16[inputValues.Length];
            using var inputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, input, TensorElementType.Float16, [input.Length], input.Length * sizeof(ushort));
            using var firstBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, first, TensorElementType.Float16, [first.Length], first.Length * sizeof(ushort));
            using var secondBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, second, TensorElementType.Float16, [second.Length], second.Length * sizeof(ushort));
            using var outputBuffer = FixedBufferOnnxValue.CreateFromMemory<global::Microsoft.ML.OnnxRuntime.Float16>(
                OrtMemoryInfo.DefaultInstance, output, TensorElementType.Float16, [output.Length], output.Length * sizeof(ushort));
            session.Run(
                ["input", "first", "second"],
                [inputBuffer, firstBuffer, secondBuffer],
                ["output"],
                [outputBuffer]);
            return output.Select(static value => (float)value).ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static int[] ExecuteOnnxInt32ThreeInputs(
        OnnxModel model,
        int[] inputValues,
        int[] firstValues,
        int[] secondValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-int32-ternary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<int>(inputValues, [inputValues.Length])),
                NamedOnnxValue.CreateFromTensor("first", new DenseTensor<int>(firstValues, [firstValues.Length])),
                NamedOnnxValue.CreateFromTensor("second", new DenseTensor<int>(secondValues, [secondValues.Length])),
            ]);
            return results.Single().AsTensor<int>().ToArray();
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
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-int32-unary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [NamedOnnxValue.CreateFromTensor("input", new DenseTensor<int>(inputValues, [inputValues.Length]))]);
            return results.Single().AsTensor<int>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static long[] ExecuteOnnxInt64ThreeInputs(
        OnnxModel model,
        long[] inputValues,
        long[] firstValues,
        long[] secondValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-int64-ternary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<long>(inputValues, [inputValues.Length])),
                NamedOnnxValue.CreateFromTensor("first", new DenseTensor<long>(firstValues, [firstValues.Length])),
                NamedOnnxValue.CreateFromTensor("second", new DenseTensor<long>(secondValues, [secondValues.Length])),
            ]);
            return results.Single().AsTensor<long>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static sbyte[] ExecuteOnnxInt8Broadcast(OnnxModel model, sbyte[] leftValues, sbyte[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-int8-shift-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<sbyte>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<sbyte>(rightValues, [1, 2])),
            ]);
            return results.Single().AsTensor<sbyte>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static sbyte[] ExecuteGeneratedInt8BroadcastModule(CompilerResult<IFile[]> generated, sbyte[] leftValues, sbyte[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int8BitwiseShift{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int8_bitwise_shift");
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int8);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int8);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<sbyte>().ToArray();
    }

    private static int[] ExecuteOnnxInt32Broadcast(OnnxModel model, int[] leftValues, int[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-int32-fmod-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<int>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<int>(rightValues, [1, 2])),
            ]);
            return results.Single().AsTensor<int>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static int[] ExecuteGeneratedInt32BroadcastModule(CompilerResult<IFile[]> generated, int[] leftValues, int[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int32Fmod{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int32_fmod");
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<int>().ToArray();
    }

    private static byte[] ExecuteOnnxUInt8Broadcast(OnnxModel model, byte[] leftValues, byte[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-uint8-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<byte>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<byte>(rightValues, [1, 2])),
            ]);
            return results.Single().AsTensor<byte>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static OnnxModel CreateSignedBitwiseShiftModel(string direction, bool useInt64, bool useInt8 = false)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        if (useInt64)
        {
            model.Graph.AddInput("left", OnnxTensorType.Create<long>([2, 1]));
            model.Graph.AddInput("right", OnnxTensorType.Create<long>([1, 2]));
            model.Graph.AddOutput("output", OnnxTensorType.Create<long>([2, 2]));
        }
        else if (useInt8)
        {
            model.Graph.AddInput("left", OnnxTensorType.Create<sbyte>([2, 1]));
            model.Graph.AddInput("right", OnnxTensorType.Create<sbyte>([1, 2]));
            model.Graph.AddOutput("output", OnnxTensorType.Create<sbyte>([2, 2]));
        }
        else
        {
            model.Graph.AddInput("left", OnnxTensorType.Create<int>([2, 1]));
            model.Graph.AddInput("right", OnnxTensorType.Create<int>([1, 2]));
            model.Graph.AddOutput("output", OnnxTensorType.Create<int>([2, 2]));
        }

        var signedCode = useInt64 ? 7L : useInt8 ? 3L : 6L;
        var unsignedCode = useInt64 ? 13L : useInt8 ? 2L : 12L;
        AddCast("cast_left", "left", unsignedCode, "left_unsigned");
        AddCast("cast_right", "right", unsignedCode, "right_unsigned");
        if (direction == "LEFT")
        {
            AddBitShift("shift", "left_unsigned", "right_unsigned", "left_unsigned_shifted", "LEFT");
            AddCast("cast_output", "left_unsigned_shifted", signedCode, "output");
            return model;
        }

        var zeroName = useInt64
            ? model.Graph.AddTensor("zero", [], [0L]).Name
            : useInt8
                ? model.Graph.AddTensor("zero", [], [(sbyte)0]).Name
                : model.Graph.AddTensor("zero", [], [0]).Name;
        var maskName = useInt64
            ? model.Graph.AddTensor("mask", [], [ulong.MaxValue]).Name
            : useInt8
                ? model.Graph.AddTensor("mask", [], [byte.MaxValue]).Name
                : model.Graph.AddTensor("mask", [], [uint.MaxValue]).Name;
        var zero = new OnnxEdge(zeroName);
        var mask = new OnnxEdge(maskName);
        var negative = new OnnxEdge("negative");
        model.Graph.AddNode(new Onnxify.Less(
            "less_than_zero",
            new Onnxify.LessInputOutputOptions
            {
                A = new OnnxEdge("left"),
                B = zero,
                C = negative,
            }));
        AddBitShift("mask_shift", mask.Name, "right_unsigned", "shifted_mask", "RIGHT");
        AddBitwiseNot("bitwise_not_mask", "shifted_mask", "sign_mask");
        AddBitShift("value_shift", "left_unsigned", "right_unsigned", "shifted_value", "RIGHT");
        AddBitwiseOr("sign_extend", "shifted_value", "sign_mask", "negative_unsigned");
        AddCast("cast_negative", "negative_unsigned", signedCode, "negative_signed");
        AddCast("cast_positive", "shifted_value", signedCode, "positive_signed");
        model.Graph.AddNode(new Onnxify.Where(
            "select_signed_shift",
            new Onnxify.WhereInputOutputOptions
            {
                Condition = negative,
                X = new OnnxEdge("negative_signed"),
                Y = new OnnxEdge("positive_signed"),
                Output = new OnnxEdge("output"),
            }));
        return model;

        void AddCast(string name, string input, long to, string output)
        {
            model.Graph.AddNode(new Onnxify.Cast(
                name,
                new Onnxify.CastInputOutputOptions
                {
                    Input = new OnnxEdge(input),
                    To = to,
                    Output = new OnnxEdge(output),
                }));
        }

        void AddBitShift(string name, string left, string right, string output, string shiftDirection)
        {
            model.Graph.AddNode(new Onnxify.BitShift(
                name,
                new Onnxify.BitShiftInputOutputOptions
                {
                    X = new OnnxEdge(left),
                    Y = new OnnxEdge(right),
                    Z = new OnnxEdge(output),
                    Direction = shiftDirection,
                }));
        }

        void AddBitwiseNot(string name, string input, string output)
        {
            model.Graph.AddNode(new Onnxify.BitwiseNot(
                name,
                new Onnxify.BitwiseNotInputOutputOptions
                {
                    X = new OnnxEdge(input),
                    Y = new OnnxEdge(output),
                }));
        }

        void AddBitwiseOr(string name, string left, string right, string output)
        {
            model.Graph.AddNode(new Onnxify.BitwiseOr(
                name,
                new Onnxify.BitwiseOrInputOutputOptions
                {
                    A = new OnnxEdge(left),
                    B = new OnnxEdge(right),
                    C = new OnnxEdge(output),
                }));
        }
    }

    private static byte[] ExecuteGeneratedUInt8BroadcastModule(CompilerResult<IFile[]> generated, byte[] leftValues, byte[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.UInt8Arithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "uint8_arithmetic");
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Byte);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<byte>().ToArray();
    }

    private static float[] ExecuteOnnxFloatInt32Broadcast(OnnxModel model, float[] leftValues, int[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-pow-mixed-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<float>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<int>(rightValues, [1, 2])),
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

    private static float[] ExecuteGeneratedFloatInt32BroadcastModule(CompilerResult<IFile[]> generated, float[] leftValues, int[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.MixedPow{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "mixed_pow");
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<float>().ToArray();
    }

    private static float[] ExecuteGeneratedHalfBroadcastModule(CompilerResult<IFile[]> generated, float[] leftValues, float[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float16Binary{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "float16_binary");
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<Half>().Select(static value => (float)value).ToArray();
    }

    private static long[] ExecuteOnnxInt64Broadcast(OnnxModel model, long[] leftValues, long[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-int64-fmod-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<long>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<long>(rightValues, [1, 2])),
            ]);
            return results.Single().AsTensor<long>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static long[] ExecuteGeneratedInt64BroadcastModule(CompilerResult<IFile[]> generated, long[] leftValues, long[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int64Fmod{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int64_fmod");
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 1L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var right = global::TorchSharp.torch.tensor(rightValues, [1L, 2L], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<long>().ToArray();
    }

    private static void AssertIntegerRemainderType<T>(
        string elementTypeName,
        T[] leftValues,
        T[] rightValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTorchTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTorchTensor)
        where T : unmanaged
    {
        var model = CreateTypedModModel(elementTypeName, elementTypeName, fmod: 0);
        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        using var eagerLeft = createTorchTensor(leftValues, [2L, 1L]);
        using var eagerRight = createTorchTensor(rightValues, [1L, 2L]);
        using var eagerOutput = eagerLeft.remainder(eagerRight);
        var expected = readTorchTensor(eagerOutput);

        Assert.Equal(expected, ExecuteGeneratedGenericBinaryModule(generated, leftValues, rightValues, createTorchTensor, readTorchTensor));
        Assert.Equal(expected, ExecuteOnnxTypedFmodBroadcast(emitted.Value!, leftValues, rightValues));
    }

    private static void AssertFmodIntegerType<T>(
        T[] leftValues,
        T[] rightValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTorchTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTorchTensor)
        where T : unmanaged
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<T>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<T>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<T>([2, 2]));
        model.Graph.AddNode(new Onnxify.Mod("fmod", new Onnxify.ModInputOutputOptions
        {
            A = left, B = right, Fmod = 1, C = output,
        }));

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        Assert.Equal("Fmod", Assert.IsType<CompilerOnnxStep>(Assert.Single(imported.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));

        using var leftTensor = createTorchTensor(leftValues, [2L, 1L]);
        using var rightTensor = createTorchTensor(rightValues, [1L, 2L]);
        using var expectedTensor = global::TorchSharp.torch.fmod(leftTensor, rightTensor);
        var expected = readTorchTensor(expectedTensor);
        Assert.Equal(expected, ExecuteGeneratedGenericBinaryModule(generated, leftValues, rightValues, createTorchTensor, readTorchTensor));
        Assert.Equal(expected, ExecuteOnnxTypedFmodBroadcast<T>(emitted.Value!, leftValues, rightValues));
    }

    private static void AssertIntegerPointwiseType<T>(
        string opType,
        T[] leftValues,
        T[] rightValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTorchTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTorchTensor)
        where T : unmanaged
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var left = model.Graph.AddInput("left", OnnxTensorType.Create<T>([2, 1]));
        var right = model.Graph.AddInput("right", OnnxTensorType.Create<T>([1, 2]));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<T>([2, 2]));
        OnnxNode node = opType switch
        {
            "Add" => new Onnxify.Add("add", new Onnxify.AddInputOutputOptions { A = left, B = right, C = output }),
            "Sub" => new Onnxify.Sub("sub", new Onnxify.SubInputOutputOptions { A = left, B = right, C = output }),
            "Mul" => new Onnxify.Mul("mul", new Onnxify.MulInputOutputOptions { A = left, B = right, C = output }),
            "Max" => new Onnxify.Max("max", new Onnxify.MaxInputOutputOptions { Data0 = [left, right], OutputMax = output }),
            "Min" => new Onnxify.Min("min", new Onnxify.MinInputOutputOptions { Data0 = [left, right], OutputMin = output }),
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        };
        model.Graph.AddNode(node);

        var imported = Compiler.CreateTreeFromOnnx(model);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var emitted = Compiler.GenerateOnnx(imported.Value!);
        Assert.True(emitted.IsSuccess, FormatDiagnostics(emitted.Diagnostics));
        using var eagerLeft = createTorchTensor(leftValues, [2L, 1L]);
        using var eagerRight = createTorchTensor(rightValues, [1L, 2L]);
        using var eagerOutput = opType switch
        {
            "Add" => eagerLeft + eagerRight,
            "Sub" => eagerLeft - eagerRight,
            "Mul" => eagerLeft * eagerRight,
            "Max" => eagerLeft.maximum(eagerRight),
            "Min" => eagerLeft.minimum(eagerRight),
            _ => throw new ArgumentOutOfRangeException(nameof(opType)),
        };
        var expected = readTorchTensor(eagerOutput);

        Assert.Equal(expected, ExecuteGeneratedGenericBinaryModule(generated, leftValues, rightValues, createTorchTensor, readTorchTensor));
        Assert.Equal(expected, ExecuteOnnxTypedFmodBroadcast(emitted.Value!, leftValues, rightValues));
    }

    private static T[] ExecuteOnnxTypedFmodBroadcast<T>(OnnxModel model, T[] leftValues, T[] rightValues)
        where T : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-fmod-{typeof(T).Name}-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<T>(leftValues, [2, 1])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<T>(rightValues, [1, 2])),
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

    private static T[] ExecuteGeneratedGenericBinaryModule<T>(
        CompilerResult<IFile[]> generated,
        T[] leftValues,
        T[] rightValues,
        Func<T[], long[], global::TorchSharp.torch.Tensor> createTorchTensor,
        Func<global::TorchSharp.torch.Tensor, T[]> readTorchTensor,
        OnnxModel? weightsModel = null)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Fmod{typeof(T).Name}{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, $"fmod_{typeof(T).Name}", weightsModel);
        using var left = createTorchTensor(leftValues, [2L, 1L]);
        using var right = createTorchTensor(rightValues, [1L, 2L]);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return readTorchTensor(output);
    }

    private static bool[] ExecuteOnnxDoubleBoolean(OnnxModel model, double[] leftValues, double[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-double-bool-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<double>(leftValues, [leftValues.Length])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<double>(rightValues, [rightValues.Length])),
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

    private static bool[] ExecuteGeneratedDoubleBooleanModule(
        CompilerResult<IFile[]> generated,
        OnnxModel weightsModel,
        double[] leftValues,
        double[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.DoubleBoolean{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "double_boolean", weightsModel);
        using var left = global::TorchSharp.torch.tensor(leftValues, [leftValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var right = global::TorchSharp.torch.tensor(rightValues, [rightValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [left, right])!;
        return output.data<bool>().ToArray();
    }

    private static double[] ExecuteOnnxDoubleUnary(OnnxModel model, double[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-double-unary-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [NamedOnnxValue.CreateFromTensor("input", new DenseTensor<double>(inputValues, [inputValues.Length]))]);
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

    private static void AssertCloseDouble(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            if (double.IsNaN(expected[index]))
            {
                Assert.True(double.IsNaN(actual[index]));
            }
            else
            {
                Assert.Equal(expected[index], actual[index], 12);
            }
        }
    }

    private static float[] ExecuteOnnx(OnnxModel model, float[] leftValues, long[] leftShape, float[] rightValues, long[] rightShape)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<float>(leftValues, leftShape.Select(static dimension => (int)dimension).ToArray())),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<float>(rightValues, rightShape.Select(static dimension => (int)dimension).ToArray())),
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

    private static float[] ExecuteOnnxScalar(OnnxModel model, float[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-arithmetic-scalar-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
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

    private static float[] ExecuteOnnxThreeInputs(OnnxModel model, string[] inputNames, float[][] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-pointwise-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var inputs = inputNames
                .Select((name, index) => NamedOnnxValue.CreateFromTensor(
                    name,
                    new DenseTensor<float>(inputValues[index], [inputValues[index].Length])))
                .ToArray();
            using var results = session.Run(inputs);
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

    private static float[] ExecuteGeneratedUnaryModule(CompilerResult<IFile[]> generated, float[] inputValues, OnnxModel? weightsModel = null)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.UnaryArithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "unary", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<float>().ToArray();
    }

    private static float[] ExecuteGeneratedHalfUnaryModule(CompilerResult<IFile[]> generated, float[] inputValues, OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float16UnaryArithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "float16_round", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<Half>().Select(static value => (float)value).ToArray();
    }

    private static float[] ExecuteGeneratedHalfThreeInputs(
        CompilerResult<IFile[]> generated,
        float[] inputValues,
        float[] firstValues,
        float[] secondValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Float16TernaryArithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "float16_ternary", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var first = global::TorchSharp.torch.tensor(firstValues, [firstValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var second = global::TorchSharp.torch.tensor(secondValues, [secondValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float16);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input, first, second])!;
        return output.data<Half>().Select(static value => (float)value).ToArray();
    }

    private static int[] ExecuteGeneratedInt32ThreeInputs(
        CompilerResult<IFile[]> generated,
        int[] inputValues,
        int[] firstValues,
        int[] secondValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int32TernaryArithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int32_ternary", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var first = global::TorchSharp.torch.tensor(firstValues, [firstValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var second = global::TorchSharp.torch.tensor(secondValues, [secondValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input, first, second])!;
        return output.data<int>().ToArray();
    }

    private static int[] ExecuteGeneratedInt32UnaryModule(CompilerResult<IFile[]> generated, int[] inputValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int32UnaryBitwise{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int32_bitwise_unary");
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<int>().ToArray();
    }

    private static long[] ExecuteGeneratedInt64ThreeInputs(
        CompilerResult<IFile[]> generated,
        long[] inputValues,
        long[] firstValues,
        long[] secondValues,
        OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Int64TernaryArithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "int64_ternary", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var first = global::TorchSharp.torch.tensor(firstValues, [firstValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var second = global::TorchSharp.torch.tensor(secondValues, [secondValues.Length], dtype: global::TorchSharp.torch.ScalarType.Int64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input, first, second])!;
        return output.data<long>().ToArray();
    }

    private static double[] ExecuteGeneratedDoubleUnaryModule(CompilerResult<IFile[]> generated, double[] inputValues, OnnxModel weightsModel)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.DoubleUnaryArithmetic{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "double_unary", weightsModel);
        using var input = global::TorchSharp.torch.tensor(inputValues, [inputValues.Length], dtype: global::TorchSharp.torch.ScalarType.Float64);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<double>().ToArray();
    }

    private static float[] ExecuteOnnxUnary(OnnxModel model, float[] inputValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-unary-arithmetic-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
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

    private static int[] ExecuteOnnxInt32(OnnxModel model)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-mod-int32-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<int>(new[] { -5, 5, -5, 5, -2, 2 }, new[] { 2, 3 })),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<int>(new[] { 2, -2, 3 }, new[] { 3 })),
            ]);
            return results.Single().AsTensor<int>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static float[] ExecuteWhereModule(CompilerResult<IFile[]> generated, bool[] conditions, float[] leftValues, float[] rightValues)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Where{Guid.NewGuid():N}",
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
        using var condition = global::TorchSharp.torch.tensor(conditions, [2L, 3L], dtype: global::TorchSharp.torch.ScalarType.Bool);
        using var left = global::TorchSharp.torch.tensor(leftValues, [2L, 3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var right = global::TorchSharp.torch.tensor(rightValues, [3L], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [condition, left, right])!;
        return output.data<float>().ToArray();
    }

    private static float[] ExecuteWhereOnnx(OnnxModel model, bool[] conditions, float[] leftValues, float[] rightValues)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-where-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [
                NamedOnnxValue.CreateFromTensor("condition", new DenseTensor<bool>(conditions, [2, 3])),
                NamedOnnxValue.CreateFromTensor("left", new DenseTensor<float>(leftValues, [2, 3])),
                NamedOnnxValue.CreateFromTensor("right", new DenseTensor<float>(rightValues, [3])),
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

    private static long[] ExecuteGeneratedCastModule(CompilerResult<IFile[]> generated, float[] values)
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.Cast{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static item => item.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "cast");
        using var input = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        return output.data<long>().ToArray();
    }

    private static double[] ExecuteGeneratedCastAsDouble(CompilerResult<IFile[]> generated, float[] values)
    {
        var compilation = CSharpCompilation.Create(
            $"Onnxify.CastDtype{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static item => item.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "cast");
        using var input = global::TorchSharp.torch.tensor(values, [values.Length], dtype: global::TorchSharp.torch.ScalarType.Float32);
        using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        using var outputDouble = output.to_type(global::TorchSharp.torch.ScalarType.Float64);
        return outputDouble.data<double>().ToArray();
    }

    private static double[] ExecuteOnnxCastRoundTripAsDouble(long targetType, Type targetClrType, float[] values)
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 25 });
        var shape = new OnnxDimension[] { new OnnxDimension<long>(values.Length) };
        var input = model.Graph.AddInput("input", OnnxTensorType.Create<float>(shape));
        var casted = model.Graph.AddValue("casted", new OnnxTensorType(targetClrType, OnnxTensorShape.Create(shape), string.Empty));
        var output = model.Graph.AddOutput("output", OnnxTensorType.Create<double>(shape));
        model.Graph.AddNode(new Onnxify.Cast("cast_to_target", new Onnxify.CastInputOutputOptions
        {
            Input = new OnnxEdge(input.Name),
            To = targetType,
            Output = new OnnxEdge(casted.Name),
        }));
        model.Graph.AddNode(new Onnxify.Cast("cast_to_double", new Onnxify.CastInputOutputOptions
        {
            Input = new OnnxEdge(casted.Name),
            To = 11,
            Output = new OnnxEdge(output.Name),
        }));

        var path = Path.Combine(Path.GetTempPath(), $"onnxify-cast-roundtrip-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run([
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(values, [values.Length])),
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

    private static Type ClrTypeForCast(string targetType)
    {
        return targetType switch
        {
            "Float32" => typeof(float),
            "Byte" => typeof(byte),
            "Int8" => typeof(sbyte),
            "UInt16" => typeof(ushort),
            "Int16" => typeof(short),
            "Int32" => typeof(int),
            "Int64" => typeof(long),
            "Bool" => typeof(bool),
            "Float16" => typeof(Half),
            "Float64" => typeof(double),
            "UInt32" => typeof(uint),
            "UInt64" => typeof(ulong),
            "BFloat16" => typeof(BFloat16),
            _ => throw new ArgumentOutOfRangeException(nameof(targetType), targetType, "Unknown ONNX Cast target."),
        };
    }

    private static Type ClrTypeForCastCode(long onnxType)
    {
        return onnxType switch
        {
            0 => typeof(float),
            4 => typeof(ushort),
            12 => typeof(uint),
            13 => typeof(ulong),
            _ => throw new ArgumentOutOfRangeException(nameof(onnxType), onnxType, "Unknown unsupported ONNX Cast target."),
        };
    }

    private static long[] ExecuteOnnxCast(OnnxModel model, float[] values)
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-cast-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(
            [NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(values, [values.Length]))]);
            return results.Single().AsTensor<long>().ToArray();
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

    private static CSharpTorchSharpSource CreateTypedSource(string methodName, CompilerElementType elementType)
    {
        var moduleType = typeof(TypedOperatorSourceFixture);
        var method = moduleType.GetMethod(methodName)!;
        var dimensions = new CompilerDimension[] { new CompilerFixedDimension(4) };
        var tensorType = new CompilerTensorType(elementType, dimensions);
        var inputNames = methodName == "BitwiseNot" ? new[] { "input" } : new[] { "left", "right" };
        var descriptor = new CompilerTorchSharpModuleDescriptor(
            moduleType.Assembly.Location,
            moduleType.FullName!,
            methodName,
            method.MetadataToken,
            inputs: inputNames.Select(name => new CompilerTorchSharpValueDescriptor(name, tensorType)),
            outputs: [new CompilerTorchSharpValueDescriptor("output", tensorType)]);
        return new CSharpTorchSharpSource(descriptor);
    }

    private static T[] ExecuteOnnxElementwise<T>(OnnxModel model, T[] leftValues, T[]? rightValues = null)
        where T : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-elementwise-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            var inputValues = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(
                    rightValues is null ? "input" : "left",
                    new DenseTensor<T>(leftValues, [leftValues.Length])),
            };
            if (rightValues is not null)
            {
                inputValues.Add(NamedOnnxValue.CreateFromTensor("right", new DenseTensor<T>(rightValues, [rightValues.Length])));
            }

            using var results = session.Run(inputValues);
            return results.Single().AsTensor<T>().ToArray();
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static string FormatDiagnostics(IReadOnlyList<CompilerDiagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => $"{diagnostic.Severity} {diagnostic.Code}: {diagnostic.Message}"));

    private static TOutput[] ExecuteOnnxTyped<TInput, TOutput>(
        OnnxModel model,
        params (string Name, TInput[] Values)[] inputs)
        where TInput : unmanaged
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-typed-pointwise-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new InferenceSession(path);
            using var results = session.Run(inputs.Select(input =>
                NamedOnnxValue.CreateFromTensor(input.Name, new DenseTensor<TInput>(input.Values, [input.Values.Length]))).ToArray());
            return results.Single().AsTensor<TOutput>().ToArray();
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static TOutput[] ExecuteGeneratedTyped<TInput, TOutput>(
        CompilerResult<IFile[]> generated,
        global::TorchSharp.torch.ScalarType inputScalarType,
        (string Name, TInput[] Values)[] inputs,
        OnnxModel? weightsModel = null)
        where TInput : unmanaged
        where TOutput : unmanaged
    {
        var source = generated.SourceCode();
        var compilation = CSharpCompilation.Create(
            $"Onnxify.TypedPointwise{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(source)],
            CompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)));
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(static type => type.Name.Contains("TorchModule", StringComparison.Ordinal));
        using var module = GeneratedModuleTestHelpers.CreateModule(moduleType, generated, "typed_pointwise", weightsModel);
        var inputTensors = inputs.Select(input => CreateTorchInputTensor(
            input.Values,
            [input.Values.Length],
            inputScalarType)).ToArray();
        try
        {
            using var output = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, inputTensors.Cast<object>().ToArray())!;
            return output.data<TOutput>().ToArray();
        }
        finally
        {
            foreach (var input in inputTensors)
            {
                input.Dispose();
            }
        }
    }

    private static global::TorchSharp.torch.Tensor CreateTorchInputTensor<TInput>(
        TInput[] values,
        long[] shape,
        global::TorchSharp.torch.ScalarType scalarType
    ) where TInput : unmanaged
    {
        if (typeof(TInput) == typeof(int) && scalarType == global::TorchSharp.torch.ScalarType.Int32)
        {
            return global::TorchSharp.torch.tensor((int[])(object)values, shape, dtype: scalarType);
        }

        if (typeof(TInput) == typeof(long) && scalarType == global::TorchSharp.torch.ScalarType.Int64)
        {
            return global::TorchSharp.torch.tensor((long[])(object)values, shape, dtype: scalarType);
        }

        throw new NotSupportedException(
            $"Typed compiler test input '{typeof(TInput).Name}' with TorchSharp dtype '{scalarType}' is unsupported."
        );
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            if (float.IsInfinity(expected[index]) || float.IsNaN(expected[index]))
            {
                Assert.Equal(expected[index], actual[index]);
                continue;
            }

            Assert.InRange(MathF.Abs(expected[index] - actual[index]), 0f, 1e-5f * MathF.Max(1f, MathF.Abs(expected[index])));
        }
    }

    private static void AssertFloat16Close(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var index = 0; index < expected.Length; index++)
        {
            if (float.IsInfinity(expected[index]) || float.IsNaN(expected[index]))
            {
                Assert.Equal(expected[index], actual[index]);
                continue;
            }

            // Allow one Float16 ULP at Logit outputs where ORT and TorchSharp round intermediates differently.
            Assert.InRange(MathF.Abs(expected[index] - actual[index]), 0f, 0.0021f);
        }
    }

    private static float ErrorFunction(float value)
    {
        var term = value;
        var sum = value;
        for (var index = 1; index <= 24; index++)
        {
            term *= -(value * value) / index;
            sum += term / ((2 * index) + 1);
        }

        var result = (2f / MathF.Sqrt(MathF.PI)) * sum;
        return result;
    }

    private sealed class TypedOperatorSourceFixture
    {
        public global::TorchSharp.torch.Tensor BitwiseAnd(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => global::TorchSharp.torch.bitwise_and(left, right);
        public global::TorchSharp.torch.Tensor BitwiseOr(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => global::TorchSharp.torch.bitwise_or(left, right);
        public global::TorchSharp.torch.Tensor BitwiseXor(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => global::TorchSharp.torch.bitwise_xor(left, right);
        public global::TorchSharp.torch.Tensor BitwiseNot(global::TorchSharp.torch.Tensor input) => global::TorchSharp.torch.bitwise_not(input);
        public global::TorchSharp.torch.Tensor FloorDivideFloat32(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => global::TorchSharp.torch.floor_divide(left, right);
        public global::TorchSharp.torch.Tensor FloorDivideFloat64(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => global::TorchSharp.torch.floor_divide(left, right);
        public global::TorchSharp.torch.Tensor FloorDivideInt32(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => global::TorchSharp.torch.floor_divide(left, right);
        public global::TorchSharp.torch.Tensor FloorDivideUInt32(global::TorchSharp.torch.Tensor left, global::TorchSharp.torch.Tensor right) => global::TorchSharp.torch.floor_divide(left, right);
    }
}
