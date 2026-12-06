using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::fake_quantize_per_channel_affine")]
internal sealed class FakeQuantizePerChannelOperator() : CompilerOperator(
    CompilerOperatorIdentity.Onnx("FakeQuantizePerChannelAffine", "com.onnxify.compiler"))
{
    private static readonly string[] ATTRIBUTE_NAMES = ["axis", "quant_min", "quant_max"];

    public override Type NodeType => typeof(FakeQuantizePerChannelAffineNode);
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
        [CompilerTorchSharpForm.Call("torch.fake_quantize_per_channel_affine")];
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ExportOnly;
    public override int MinimumInputCount => 3;
    public override int MaximumInputCount => 3;
    public override IReadOnlyList<string> AttributeNames => ATTRIBUTE_NAMES;

    public override string PrintTorchSharp(CompilerOnnxStep operation)
    {
        var inputs = operation.Node.Inputs.Select(static edge => CompilerCSharpNaming.Identifier(edge.Name));
        var axis = ReadIntegerAttribute(operation.Node, "axis");
        var quantMin = ReadIntegerAttribute(operation.Node, "quant_min");
        var quantMax = ReadIntegerAttribute(operation.Node, "quant_max");
        return $"torch.fake_quantize_per_channel_affine({string.Join(", ", inputs)}, {axis}, {quantMin}, {quantMax})";
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (node.Inputs.Count != 3 || node.Outputs.Count != 1)
        {
            return "FakeQuantizePerChannelAffine requires input, scale, zero_point, and one output.";
        }

        var quantMin = ReadIntegerAttribute(node, "quant_min");
        var quantMax = ReadIntegerAttribute(node, "quant_max");
        if (!FakeQuantizePerTensorOperator.IsSupportedRange(quantMin, quantMax))
        {
            return "FakeQuantizePerChannelAffine supports only quantization ranges (0, 127), (0, 255), and (-128, 127).";
        }

        if (!knownTypes.TryGetValue(node.Inputs[0].Name, out var inputType)
            || inputType is not CompilerTensorType inputTensor
            || inputTensor.ElementType is not (CompilerElementType.Float16 or CompilerElementType.Float32 or CompilerElementType.Float64 or CompilerElementType.BFloat16))
        {
            return "FakeQuantizePerChannelAffine requires a statically known Float16, Float32, Float64, or BFloat16 input tensor.";
        }

        if (knownTypes.TryGetValue(node.Inputs[1].Name, out var scaleType)
            && scaleType is CompilerTensorType scaleTensor
            && scaleTensor.ElementType is not (CompilerElementType.Float32 or CompilerElementType.Unknown))
        {
            return "FakeQuantizePerChannelAffine scale must have Float32 element type.";
        }

        if (knownTypes.TryGetValue(node.Inputs[2].Name, out var zeroPointType)
            && zeroPointType is CompilerTensorType zeroPointTensor
            && zeroPointTensor.ElementType is not (CompilerElementType.Int32 or CompilerElementType.Unknown))
        {
            return "FakeQuantizePerChannelAffine zero_point must have Int32 element type.";
        }

        var axis = ReadIntegerAttribute(node, "axis");
        var rank = inputTensor.Dimensions?.Count;
        if (rank is { } knownRank)
        {
            if (knownRank == 0)
            {
                return "FakeQuantizePerChannelAffine requires an input with rank greater than zero.";
            }

            if (axis < 0)
            {
                axis += knownRank;
            }

            if (axis < 0 || axis >= knownRank)
            {
                return "FakeQuantizePerChannelAffine axis must be within the input rank.";
            }
        }

        var scaleDimensions = GetDimensions(knownTypes, node.Inputs[1].Name);
        var zeroPointDimensions = GetDimensions(knownTypes, node.Inputs[2].Name);
        if (scaleDimensions is { Count: not 1 } || zeroPointDimensions is { Count: not 1 })
        {
            return "FakeQuantizePerChannelAffine scale and zero_point must be rank-one tensors.";
        }

        if (scaleDimensions is { Count: 1 } && zeroPointDimensions is { Count: 1 }
            && scaleDimensions[0] is CompilerFixedDimension scaleLength
            && zeroPointDimensions[0] is CompilerFixedDimension zeroPointLength
            && scaleLength.Value != zeroPointLength.Value)
        {
            return "FakeQuantizePerChannelAffine scale and zero_point must have the same channel length.";
        }

        if (rank is { } inputRank
            && scaleDimensions is { Count: 1 }
            && axis >= 0 && axis < inputRank
            && inputTensor.Dimensions![checked((int)axis)] is CompilerFixedDimension inputChannelLength
            && scaleDimensions[0] is CompilerFixedDimension parameterChannelLength
            && inputChannelLength.Value != parameterChannelLength.Value)
        {
            return "FakeQuantizePerChannelAffine scale length must match the input size on axis.";
        }

        return ValidateOutputElementType(node, knownTypes, inputTensor.ElementType);
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (expression is not CompilerInvocationExpression invocation || invocation.Arguments.Count != 6)
        {
            throw context.Unsupported(expression, "fake_quantize_per_channel_affine requires input, scale, zero_point, axis, quant_min, and quant_max arguments.");
        }

        var input = context.RequireTensorReference(invocation.Arguments[0], OnnxName);
        var scale = context.RequireTensorReference(invocation.Arguments[1], OnnxName);
        var zeroPoint = context.RequireTensorReference(invocation.Arguments[2], OnnxName);

        if (GetInputTensorType(context, input.Name)?.ElementType is not (CompilerElementType.Float16 or CompilerElementType.Float32 or CompilerElementType.Float64 or CompilerElementType.BFloat16))
        {
            throw context.Unsupported(invocation.Arguments[0], "fake_quantize_per_channel_affine requires a statically known Float16, Float32, Float64, or BFloat16 input tensor.");
        }

        var scaleType = GetInputTensorType(context, scale.Name);
        if (scaleType?.ElementType != CompilerElementType.Float32)
        {
            throw context.Unsupported(invocation.Arguments[1], "fake_quantize_per_channel_affine scale must have Float32 element type.");
        }

        var zeroPointType = GetInputTensorType(context, zeroPoint.Name);
        if (zeroPointType?.ElementType != CompilerElementType.Int32)
        {
            throw context.Unsupported(invocation.Arguments[2], "fake_quantize_per_channel_affine zero_point must have Int32 element type.");
        }

        if (scaleType.Dimensions is not { Count: 1 } || zeroPointType.Dimensions is not { Count: 1 })
        {
            throw context.Unsupported(expression, "fake_quantize_per_channel_affine scale and zero_point must have statically known rank one.");
        }

        if (scaleType.Dimensions[0] is CompilerFixedDimension scaleLength
            && zeroPointType.Dimensions[0] is CompilerFixedDimension zeroPointLength
            && scaleLength.Value != zeroPointLength.Value)
        {
            throw context.Unsupported(expression, "fake_quantize_per_channel_affine scale and zero_point must have the same channel length.");
        }

        if (!TryReadInteger(invocation.Arguments[3], out var axis)
            || !TryReadInteger(invocation.Arguments[4], out var quantMin)
            || !TryReadInteger(invocation.Arguments[5], out var quantMax))
        {
            throw context.Unsupported(expression, "fake_quantize_per_channel_affine axis, quant_min, and quant_max must be compile-time integer literals.");
        }

        if (!FakeQuantizePerTensorOperator.IsSupportedRange(quantMin, quantMax))
        {
            throw context.Unsupported(expression, "fake_quantize_per_channel_affine supports only quantization ranges (0, 127), (0, 255), and (-128, 127).");
        }

        var dimensions = GetInputTensorType(context, input.Name)?.Dimensions;
        if (dimensions is null)
        {
            if (axis < 0)
            {
                throw context.Unsupported(invocation.Arguments[3], "A negative fake_quantize_per_channel_affine axis requires statically known input rank.");
            }
        }
        else
        {
            if (dimensions.Count == 0)
            {
                throw context.Unsupported(invocation.Arguments[3], "fake_quantize_per_channel_affine requires an input with rank greater than zero.");
            }

            if (axis < 0)
            {
                axis += dimensions.Count;
            }

            if (axis < 0 || axis >= dimensions.Count)
            {
                throw context.Unsupported(invocation.Arguments[3], "fake_quantize_per_channel_affine axis must be within the input rank.");
            }

            if (dimensions[checked((int)axis)] is CompilerFixedDimension inputChannelLength
                && scaleType.Dimensions[0] is CompilerFixedDimension parameterChannelLength
                && inputChannelLength.Value != parameterChannelLength.Value)
            {
                throw context.Unsupported(invocation.Arguments[1], "fake_quantize_per_channel_affine scale length must match the input size on axis.");
            }
        }

        context.AddOperation(
            this,
            [input, scale, zeroPoint],
            [
                new CompilerAttribute("axis", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, axis)),
                new CompilerAttribute("quant_min", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, quantMin)),
                new CompilerAttribute("quant_max", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, quantMax)),
            ],
            expression.Span);
        return true;
    }

    public override CompilerOnnxStep CreateNode(
        string name,
        IEnumerable<CompilerValueReference> inputs,
        IEnumerable<CompilerValueReference> outputs,
        IEnumerable<CompilerAttribute>? attributes = null,
        CompilerSourceSpan? span = null)
    {
        var onnxAttributes = (attributes ?? [])
            .Select(static attribute => attribute.Value is CompilerSignedIntegerLiteral integer
                ? new OnnxAttribute<long>(attribute.Name, integer.Value)
                : throw new InvalidOperationException($"Unsupported fake-quantization attribute '{attribute.Name}'."))
            .Cast<OnnxAttribute>()
            .ToArray();
        return new CompilerOnnxStep(
            new FakeQuantizePerChannelAffineNode(
                name,
                inputs.Select(static input => (IOnnxGraphEdge)new OnnxEdge(input.Name)),
                outputs.Select(static output => (IOnnxGraphEdge)new OnnxEdge(output.Name)),
                onnxAttributes),
            Descriptor,
            span,
            name);
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {
        string Name(string suffix) => graph.NextName($"{operation.Name}__{suffix}");

        var input = operation.Node.Inputs[0];
        var output = new OnnxEdge(operation.Node.Outputs[0].Name);
        var scale = operation.Node.Inputs[1];
        var zeroPoint = operation.Node.Inputs[2];
        var axis = ReadIntegerAttribute(operation.Node, "axis");
        var quantMin = ReadIntegerAttribute(operation.Node, "quant_min");
        var quantMax = ReadIntegerAttribute(operation.Node, "quant_max");
        var quantizedType = quantMin == 0 ? CompilerElementType.UInt8 : CompilerElementType.Int8;

        var inputType = GetTensorElementType(graph, input.Name);
        var castInput = new OnnxEdge(input.Name);
        if (inputType != CompilerElementType.Float32)
        {
            castInput = new OnnxEdge(Name("float_input"));
            graph.AddNode(new Onnxify.Cast(
                Name("cast_input"),
                new Onnxify.CastInputOutputOptions { Input = new OnnxEdge(input.Name), To = 1, Output = castInput }));
        }

        var castZeroPoint = new OnnxEdge(Name("quantized_zero_point"));
        graph.AddNode(new Onnxify.Cast(
            Name("cast_zero_point"),
            new Onnxify.CastInputOutputOptions
            {
                Input = new OnnxEdge(zeroPoint.Name),
                To = quantizedType == CompilerElementType.UInt8 ? 2 : 3,
                Output = castZeroPoint,
            }));

        var quantized = new OnnxEdge(Name("quantized"));
        graph.AddNode(new Onnxify.QuantizeLinear(
            Name("quantize"),
            new Onnxify.QuantizeLinearInputOutputOptions
            {
                X = castInput,
                YScale = new OnnxEdge(scale.Name),
                YZeroPoint = castZeroPoint,
                Axis = axis,
                Y = quantized,
            }));

        if (quantMin == 0 && quantMax == 127)
        {
            IOnnxGraphEdge max = graph.AddTensor(
                Name("quant_max"),
                [],
                [checked((byte)quantMax)]);
            var clipped = new OnnxEdge(Name("quantized_clipped"));
            graph.AddNode(new Onnxify.Min(
                Name("clip"),
                new Onnxify.MinInputOutputOptions { Data0 = [quantized, max], OutputMin = clipped }));
            quantized = clipped;
        }

        var dequantized = inputType == CompilerElementType.Float32 ? output : new OnnxEdge(Name("dequantized"));
        graph.AddNode(new Onnxify.DequantizeLinear(
            Name("dequantize"),
            new Onnxify.DequantizeLinearInputOutputOptions
            {
                X = quantized,
                XScale = new OnnxEdge(scale.Name),
                XZeroPoint = castZeroPoint,
                Axis = axis,
                Y = dequantized,
            }));

        if (inputType != CompilerElementType.Float32)
        {
            graph.AddNode(new Onnxify.Cast(
                operation.Name,
                new Onnxify.CastInputOutputOptions { Input = dequantized, To = GetCastTargetCode(inputType), Output = output }));
        }
    }

    private static CompilerTensorType? GetInputTensorType(TorchSharpOperatorScanContext context, string name) =>
        context.Inputs.FirstOrDefault(value => string.Equals(value.Name, name, StringComparison.Ordinal))?.Type as CompilerTensorType;

    private static CompilerElementType GetTensorElementType(OnnxGraph graph, string inputName) =>
        graph.GetValue(inputName) switch
        {
            OnnxValue { Type: OnnxTensorType tensorType } when IsHalfType(tensorType.Type) => CompilerElementType.Float16,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(float) => CompilerElementType.Float32,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(double) => CompilerElementType.Float64,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(global::Onnxify.Data.Numerics.BFloat16) => CompilerElementType.BFloat16,
            _ => throw new CompilerConversionException(CompilerDiagnosticCodes.Unsupported, "FakeQuantizePerChannelAffine requires known Float16, Float32, Float64, or BFloat16 input metadata."),
        };

    private static bool IsHalfType(Type type) =>
        string.Equals(type.FullName, "System.Half", StringComparison.Ordinal);

    private static long GetCastTargetCode(CompilerElementType type) => type switch
    {
        CompilerElementType.Float16 => 10,
        CompilerElementType.Float32 => 1,
        CompilerElementType.Float64 => 11,
        CompilerElementType.BFloat16 => 16,
        _ => throw new CompilerConversionException(CompilerDiagnosticCodes.Unsupported, $"Unsupported fake-quant input type '{type}'."),
    };

    private static IReadOnlyList<CompilerDimension>? GetDimensions(
        IReadOnlyDictionary<string, CompilerType> knownTypes,
        string name) => knownTypes.TryGetValue(name, out var type) && type is CompilerTensorType tensor ? tensor.Dimensions : null;

    private static bool TryReadInteger(CompilerExpression expression, out long value)
    {
        value = expression is CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral signed }
            ? signed.Value
            : expression is CompilerLiteralExpression { Literal: CompilerUnsignedIntegerLiteral unsigned } && unsigned.Value <= long.MaxValue
                ? (long)unsigned.Value
                : 0;
        return expression is CompilerLiteralExpression
            {
                Literal: CompilerSignedIntegerLiteral or CompilerUnsignedIntegerLiteral { Value: <= long.MaxValue },
            };
    }

    private static long ReadIntegerAttribute(OnnxNode node, string name) =>
        Convert.ToInt64(node.Attributes.First(attribute => attribute.Name == name).GetValue(), System.Globalization.CultureInfo.InvariantCulture);
}

internal sealed class FakeQuantizePerChannelAffineNode(
    string name,
    IEnumerable<IOnnxGraphEdge> inputs,
    IEnumerable<IOnnxGraphEdge> outputs,
    IEnumerable<OnnxAttribute> attributes
) : OnnxNode(
    name,
    "FakeQuantizePerChannelAffine",
    "com.onnxify.compiler",
    string.Empty,
    inputs,
    outputs,
    attributes);
